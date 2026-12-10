"""
External validation of the final My Med Logistic Regression pipeline on
GSE96058 (SCAN-B, Sweden; Illumina RNA-seq; 3,273 primary breast tumours).

The script performs the checks listed in the README before any metric is
reported:

1. Sample/label matching: GEO series-matrix titles (F1, F2, ...) are matched
   one-to-one to expression-file columns; technical replicates ("...repl")
   are excluded so that each tumour is counted once.
2. Gene identifiers: the 500 genes selected by the fitted pipeline are
   matched to GSE96058 gene symbols by exact name; outdated TCGA symbols are
   then resolved through unique HGNC "previous symbol" entries. Missing and
   duplicated symbols are reported.
3. Platform / preprocessing compatibility: TCGA values are log2(RSEM+1),
   GSE96058 values are log2(FPKM+0.1). The two scales are not directly
   comparable, so two analyses are reported:
     - PRIMARY  "cohort_standardized": each selected gene is z-scored within
       GSE96058 using unlabelled cohort statistics, then passed to the fitted
       Logistic Regression classifier (equivalent to replacing the TCGA
       StandardScaler mean/std with GSE96058 mean/std). No GSE96058 labels
       are used and nothing is refitted.
     - SENSITIVITY "cohort_standardized_exact_symbols_only": as above,
       without HGNC symbol resolution.
     - SENSITIVITY "raw_scale": values are passed through the unchanged
       fitted pipeline, to quantify the effect of the scale mismatch.
4. Leakage: TCGA (USA) and SCAN-B (Sweden) are independent cohorts; the
   model is loaded from disk and never refitted. The script asserts that no
   GSE96058 sample identifier appears in the TCGA training manifest.
5. Metrics: accuracy, balanced accuracy, macro F1, weighted F1 with
   stratified bootstrap 95% confidence intervals, per-subtype report,
   confusion matrix and per-instrument breakdown.

Reference labels are the PAM50 calls supplied by the GSE96058 submitters.
They are algorithmic subtype calls, not an independent ground truth.
"""

import gzip
import json
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "external" / "GSE96058"
EXPRESSION_FILE = (
    DATA_DIR
    / "GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz"
)
SERIES_FILES = sorted(DATA_DIR.glob("GSE96058-GPL*_series_matrix.txt.gz"))
MODEL_PATH = ROOT / "models" / "candidate" / "explainable_logistic_regression.joblib"
TCGA_MANIFEST = ROOT / "reports" / "alignment_candidate" / "all_matched_labels.csv"
HGNC_FILE = ROOT / "data" / "external" / "HGNC" / "hgnc_complete_set.txt"
OUTPUT_DIR = ROOT / "reports" / "external_validation" / "GSE96058"

LABELS = ["Basal", "Her2", "LumA", "LumB", "Normal"]
N_BOOTSTRAP = 1000
RANDOM_STATE = 42


# ------------------------------------------------------------------
# 1. Sample metadata and labels
# ------------------------------------------------------------------

def clean(value):
    return value.strip().strip('"')


def read_series_matrix(path):
    platform = re.search(r"(GPL\d+)", path.name).group(1)
    fields = {}
    characteristics = {}

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            parts = [clean(x) for x in line.rstrip("\r\n").split("\t")]
            key, values = parts[0], parts[1:]
            if key == "!Sample_geo_accession":
                fields["gsm"] = values
            elif key == "!Sample_title":
                fields["title"] = values
            elif key == "!Sample_characteristics_ch1" and values:
                name = values[0].split(":", 1)[0].strip().lower()
                characteristics[name] = [
                    v.split(":", 1)[1].strip() if ":" in v else "" for v in values
                ]

    n = len(fields["gsm"])
    meta = pd.DataFrame({
        "gsm": fields["gsm"],
        "title": fields["title"],
        "platform": platform,
        "instrument": characteristics.get("instrument model", [""] * n),
        "scanb_external_id": characteristics.get("scan-b external id", [""] * n),
        "pam50_reference": characteristics.get("pam50 subtype", [""] * n),
    })
    return meta


def load_metadata():
    if not SERIES_FILES:
        raise FileNotFoundError(f"No series matrix files in {DATA_DIR}")
    meta = pd.concat([read_series_matrix(p) for p in SERIES_FILES], ignore_index=True)

    if meta["gsm"].duplicated().any():
        raise ValueError("Duplicate GSM accessions across series matrices.")
    if meta["title"].duplicated().any():
        raise ValueError("Duplicate sample titles across series matrices.")
    return meta


# ------------------------------------------------------------------
# 2. Expression (streamed: only the genes the model uses are kept)
# ------------------------------------------------------------------

def previous_symbol_candidates(genes, tcga_features):
    """Map outdated gene symbols to current HGNC symbols.

    Only HGNC 'prev_symbol' entries are used (aliases are ambiguous). A gene
    is mapped only if exactly one approved symbol lists it as a previous
    symbol and that symbol is not itself a separate TCGA feature.
    """
    if not HGNC_FILE.exists():
        print(f"   HGNC table not found ({HGNC_FILE}); using exact symbols only.")
        return {}

    hgnc = pd.read_csv(
        HGNC_FILE, sep="\t", usecols=["symbol", "prev_symbol", "status"], dtype=str
    )
    hgnc = hgnc[hgnc["status"] == "Approved"].dropna(subset=["prev_symbol"])
    prev = (
        hgnc.assign(prev_symbol=hgnc["prev_symbol"].str.split("|"))
        .explode("prev_symbol")
    )
    prev["prev_symbol"] = prev["prev_symbol"].str.strip()

    tcga_features = set(tcga_features)
    mapping = {}
    for gene in genes:
        hits = prev.loc[prev["prev_symbol"] == gene, "symbol"].unique()
        if len(hits) == 1 and hits[0] not in tcga_features:
            mapping[gene] = hits[0]
    return mapping


def read_expression(required_genes):
    required = set(required_genes)
    rows, gene_counts = {}, Counter()

    with gzip.open(EXPRESSION_FILE, "rt", encoding="utf-8") as f:
        header = [clean(x) for x in f.readline().rstrip("\r\n").split(",")]
        columns = header[1:]
        total_genes = 0
        for line in f:
            total_genes += 1
            gene, rest = line.split(",", 1)
            gene = clean(gene)
            if gene in required:
                gene_counts[gene] += 1
                rows[gene] = np.array(rest.rstrip("\r\n").split(","), dtype=float)

    duplicated = sorted(g for g, c in gene_counts.items() if c > 1)
    if duplicated:
        raise ValueError(f"Duplicated gene symbols among selected genes: {duplicated}")

    expr = pd.DataFrame(rows, index=columns)  # samples x genes
    return expr, columns, total_genes


# ------------------------------------------------------------------
# 3. Metrics
# ------------------------------------------------------------------

def metric_dict(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0),
    }


def bootstrap_ci(y_true, y_pred, rng):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    idx_by_class = [np.flatnonzero(y_true == c) for c in LABELS]
    samples = []
    for _ in range(N_BOOTSTRAP):
        idx = np.concatenate([rng.choice(i, size=len(i), replace=True) for i in idx_by_class if len(i)])
        samples.append(metric_dict(y_true[idx], y_pred[idx]))
    boot = pd.DataFrame(samples)
    return boot.quantile(0.025), boot.quantile(0.975)


def evaluate(name, y_true, y_pred, meta, rng):
    out = OUTPUT_DIR / name
    out.mkdir(parents=True, exist_ok=True)

    point = metric_dict(y_true, y_pred)
    low, high = bootstrap_ci(y_true, y_pred, rng)
    overall = pd.DataFrame({
        "metric": list(point),
        "value": list(point.values()),
        "ci95_low": [low[m] for m in point],
        "ci95_high": [high[m] for m in point],
    })
    overall.to_csv(out / "overall_metrics.csv", index=False)

    report = pd.DataFrame(
        classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    ).transpose()
    report.to_csv(out / "subtype_classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    pd.DataFrame(
        cm,
        index=[f"Actual_{c}" for c in LABELS],
        columns=[f"Predicted_{c}" for c in LABELS],
    ).to_csv(out / "confusion_matrix.csv")

    by_instrument = []
    for instrument, group in meta.groupby("instrument"):
        m = metric_dict(y_true[group.index], y_pred[group.index])
        by_instrument.append({"instrument": instrument, "samples": len(group), **m})
    pd.DataFrame(by_instrument).to_csv(out / "metrics_by_instrument.csv", index=False)

    predicted_dist = pd.Series(y_pred).value_counts().reindex(LABELS, fill_value=0)
    print(f"\n[{name}]")
    print(overall.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("Predicted subtype counts:", predicted_dist.to_dict())
    return overall


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checks = {}

    print("1. Loading fitted model (not refitted)...")
    model = joblib.load(MODEL_PATH)
    feature_names = np.asarray(model.feature_names_in_)
    imputer = model.named_steps["imputer"]
    var_mask = model.named_steps["remove_constant_genes"].get_support()
    sel_mask = model.named_steps["feature_selection"].get_support()
    scaler = model.named_steps["scaling"]
    classifier = model.named_steps["classifier"]

    after_var = feature_names[var_mask]
    selected = list(after_var[sel_mask])
    tcga_median = pd.Series(imputer.statistics_, index=feature_names)
    print(f"   Selected genes used by classifier: {len(selected)}")

    print("2. Reading GEO sample metadata...")
    meta = load_metadata()
    checks["geo_samples_in_series_matrices"] = len(meta)
    checks["geo_platforms"] = meta["platform"].value_counts().to_dict()

    print("3. Resolving outdated gene symbols with HGNC previous symbols...")
    hgnc_candidates = previous_symbol_candidates(selected, feature_names)

    print("4. Streaming expression file (selected genes only)...")
    expr, columns, total_genes = read_expression(set(selected) | set(hgnc_candidates.values()))
    checks["expression_file_genes"] = total_genes
    checks["expression_file_columns"] = len(columns)
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate sample columns in expression file.")

    replicate_cols = [c for c in columns if c.endswith("repl")]
    checks["technical_replicate_columns_excluded"] = len(replicate_cols)
    expr = expr.drop(index=replicate_cols)

    # One-to-one match between expression columns and GEO sample titles.
    meta = meta[~meta["title"].str.endswith("repl")]
    expr_ids, meta_ids = set(expr.index), set(meta["title"])
    checks["expression_samples_without_metadata"] = len(expr_ids - meta_ids)
    checks["metadata_samples_without_expression"] = len(meta_ids - expr_ids)
    shared = [s for s in meta["title"] if s in expr_ids]
    meta = meta.set_index("title").loc[shared].reset_index()
    expr = expr.loc[shared]
    assert list(expr.index) == list(meta["title"])

    # Patient-level duplication check within the cohort.
    patient_key = meta["scanb_external_id"].str.split(".").str[:2].str.join(".")
    checks["duplicate_scanb_case_ids"] = int(patient_key.duplicated().sum())

    # Leakage check against the TCGA training manifest.
    if TCGA_MANIFEST.exists():
        tcga = pd.read_csv(TCGA_MANIFEST)
        tcga_ids = set(tcga.astype(str).stack().str.strip())
        overlap = (set(meta["title"]) | set(meta["gsm"]) | set(meta["scanb_external_id"])) & tcga_ids
        checks["identifier_overlap_with_tcga_training"] = len(overlap)
        if overlap:
            raise ValueError(f"GSE96058 identifiers found in TCGA training data: {sorted(overlap)[:5]}")

    # Label checks.
    checks["reference_label_counts_before_filter"] = meta["pam50_reference"].value_counts().to_dict()
    keep = meta["pam50_reference"].isin(LABELS)
    checks["samples_excluded_missing_or_unknown_label"] = int((~keep).sum())
    meta = meta[keep].reset_index(drop=True)
    expr = expr.loc[meta["title"]].reset_index(drop=True)
    checks["evaluated_samples"] = len(meta)
    print(f"   Evaluated tumours: {len(meta)}")

    # Gene-identifier checks: exact symbol first, then unique HGNC previous symbol.
    source, method = {}, {}
    for g in selected:
        if g in expr.columns:
            source[g], method[g] = g, "exact"
        elif g in hgnc_candidates and hgnc_candidates[g] in expr.columns:
            source[g], method[g] = hgnc_candidates[g], "hgnc_previous_symbol"
        else:
            source[g], method[g] = None, "missing"
    used = [v for v in source.values() if v]
    if len(used) != len(set(used)):
        raise ValueError("Two model genes map to the same GSE96058 gene.")

    exact = [g for g in selected if method[g] == "exact"]
    resolved = [g for g in selected if method[g] != "missing"]
    missing = [g for g in selected if method[g] == "missing"]
    checks["selected_genes_exact_symbol_match"] = len(exact)
    checks["selected_genes_hgnc_previous_symbol_match"] = len(resolved) - len(exact)
    checks["selected_genes_missing"] = len(missing)
    checks["selected_genes_missing_list"] = missing

    def stat(g, fn):
        return fn(expr[source[g]]) if source[g] else np.nan

    pd.DataFrame({
        "gene": selected,
        "gse96058_symbol": [source[g] or "" for g in selected],
        "match_method": [method[g] for g in selected],
        "tcga_scaler_mean": scaler.mean_,
        "tcga_scaler_std": scaler.scale_,
        "gse96058_mean": [stat(g, lambda s: s.mean()) for g in selected],
        "gse96058_std": [stat(g, lambda s: s.std(ddof=0)) for g in selected],
    }).to_csv(OUTPUT_DIR / "selected_feature_mapping.csv", index=False)
    print(f"   Selected genes: {len(exact)} exact, {len(resolved) - len(exact)} via HGNC, "
          f"{len(missing)} missing (of {len(selected)})")
    if missing:
        print(f"   Missing genes: {missing}")

    cols = [source[g] for g in resolved]
    checks["missing_expression_cells_in_selected_genes"] = int(expr[cols].isna().sum().sum())

    y_true = meta["pam50_reference"].to_numpy()
    rng = np.random.default_rng(RANDOM_STATE)
    results = {}

    def standardized_matrix(genes):
        """Within-cohort z-scores; genes not available are set to z = 0."""
        Z = pd.DataFrame(0.0, index=expr.index, columns=selected)
        values = expr[[source[g] for g in genes]].to_numpy()
        mu, sd = values.mean(axis=0), values.std(axis=0)
        sd[sd == 0] = 1.0
        Z[genes] = (values - mu) / sd
        return Z.to_numpy()

    # ---- PRIMARY: within-cohort standardisation, HGNC-resolved genes ----
    Z = standardized_matrix(resolved)
    pred_std = classifier.predict(Z)
    proba_std = classifier.predict_proba(Z)
    results["cohort_standardized"] = evaluate("cohort_standardized", y_true, pred_std, meta, rng)

    # ---- SENSITIVITY 1: exact symbol matches only ----
    pred_exact = classifier.predict(standardized_matrix(exact))
    results["cohort_standardized_exact_symbols_only"] = evaluate(
        "cohort_standardized_exact_symbols_only", y_true, pred_exact, meta, rng
    )

    # ---- SENSITIVITY 2: unchanged fitted pipeline on raw GSE96058 scale ----
    X_raw = pd.DataFrame(
        np.tile(tcga_median.to_numpy(), (len(expr), 1)),
        columns=feature_names,
    )  # unmatched genes take the TCGA training median (the pipeline's imputer value)
    X_raw[resolved] = expr[cols].to_numpy()
    pred_raw = model.predict(X_raw)
    results["raw_scale"] = evaluate("raw_scale", y_true, pred_raw, meta, rng)

    predictions = meta[["title", "gsm", "platform", "instrument", "pam50_reference"]].copy()
    predictions["predicted_cohort_standardized"] = pred_std
    predictions["predicted_exact_symbols_only"] = pred_exact
    predictions["predicted_raw_scale"] = pred_raw
    for i, c in enumerate(classifier.classes_):
        predictions[f"prob_{c}_cohort_standardized"] = proba_std[:, i]
    predictions.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

    counts = lambda v: pd.Series(v).value_counts().reindex(LABELS, fill_value=0)
    pd.DataFrame({
        "reference_count": counts(y_true),
        "predicted_cohort_standardized": counts(pred_std),
        "predicted_exact_symbols_only": counts(pred_exact),
        "predicted_raw_scale": counts(pred_raw),
    }).rename_axis("subtype").to_csv(OUTPUT_DIR / "subtype_distribution.csv")

    summary = pd.concat(
        [df.assign(analysis=k) for k, df in results.items()], ignore_index=True
    )[["analysis", "metric", "value", "ci95_low", "ci95_high"]]
    summary.to_csv(OUTPUT_DIR / "summary_metrics.csv", index=False)

    with open(OUTPUT_DIR / "validation_checks.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=2, default=str)

    print("\nValidation checks:")
    print(json.dumps(checks, indent=2, default=str))
    print(f"\nOutputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
