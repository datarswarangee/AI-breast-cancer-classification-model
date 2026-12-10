# My Med: AI-Powered Breast Cancer Molecular Subtype Classification

MyMedAI is a research-oriented machine learning project that investigates the classification of breast cancer molecular subtypes using gene expression data. It uses publicly available TCGA breast cancer data to compare machine learning models and provides a dashboard for exploring model outputs and evaluation results.

**Project status:** Internal model evaluation completed; independent external validation on GSE96058 (3,273 SCAN-B tumours) completed.

> **My Med** is an educational and research prototype. It is not a clinically validated diagnostic system and must not be used to make medical decisions, recommend treatments, or replace professional medical assessment.

## Table of Contents

- [Overview](#overview)
- [Objectives](#objectives)
- [Molecular Subtypes](#molecular-subtypes)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Current Results](#current-results)
- [Dashboard](#dashboard)
- [External Validation](#external-validation)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Limitations](#limitations)
- [Reproducibility](#reproducibility)
- [Ethical Considerations](#ethical-considerations)
- [References](#references)
- [Author](#author)

## Overview

Breast cancer comprises biologically distinct molecular subtypes with different gene expression patterns. MyMedAI explores whether supervised machine learning can identify these subtypes from gene expression measurements.

The project focuses on:

- Preparing public gene expression and subtype-label datasets.
- Comparing Logistic Regression and Random Forest classifiers.
- Evaluating performance using class-sensitive metrics.
- Investigating selected gene features.
- Building a dashboard to present analysis results.
- Evaluating generalizability on an independent public dataset.

## Objectives

1. Develop a reproducible gene expression classification pipeline.
2. Compare multiple machine learning algorithms using patient-grouped cross-validation.
3. Evaluate performance using accuracy, balanced accuracy, macro F1, and weighted F1.
4. Examine performance across individual molecular subtypes.
5. Investigate the feasibility of independent external validation.
6. Present results through a research dashboard.

## Molecular Subtypes

The dataset uses five subtype categories:

| Label | Description |
|---|---|
| LumA | Luminal A |
| LumB | Luminal B |
| Basal | Basal-like |
| Her2 | HER2-enriched |
| Normal | Normal-like |

These are molecular expression-based categories. They should not be interpreted as direct equivalents of clinical diagnoses or treatment recommendations.

## Dataset

### Primary dataset

The project uses publicly available breast cancer gene expression and subtype-label data derived from The Cancer Genome Atlas (TCGA).

**Current processed candidate dataset:**

- 956 labelled tissue samples
- 20,530 gene-expression features
- 844 unique patients
- Five subtype classes

| Subtype | Sample count |
|---|---:|
| LumA | 434 |
| LumB | 194 |
| Basal | 142 |
| Normal | 119 |
| Her2 | 67 |
| **Total** | **956** |

Samples from the same patient may be correlated. The evaluation therefore uses patient-grouped cross-validation to reduce the risk of information leakage between training and validation folds.

**Data source:** [The Cancer Genome Atlas (TCGA)](https://www.cancer.gov/ccg/research/genome-sequencing/tcga)

## Methodology

The current workflow includes:

1. **Data preparation:** Align expression features with molecular subtype labels and verify sample consistency.
2. **Patient grouping:** Keep samples from the same patient in the same cross-validation fold.
3. **Preprocessing:** Apply the fitted pipeline's feature filtering, feature selection, and scaling steps.
4. **Model training:** Compare Logistic Regression and Random Forest classifiers.
5. **Evaluation:** Use five-fold stratified group cross-validation.
6. **Feature selection:** Evaluate a Logistic Regression pipeline selecting 500 features.
7. **Reporting:** Save evaluation results and expose relevant outputs through the dashboard.

The fitted Logistic Regression pipeline includes constant-feature removal, feature selection, scaling, and classification.

## Current Results

The following are the existing five-fold grouped cross-validation results on the primary dataset.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.9174 ± 0.0223 | 0.8944 ± 0.0225 |
| Balanced accuracy | 0.9184 ± 0.0292 | 0.9001 ± 0.0322 |
| Macro F1 | 0.9158 ± 0.0216 | 0.8955 ± 0.0254 |
| Weighted F1 | 0.9179 ± 0.0222 | 0.8953 ± 0.0230 |

### Interpretation

Logistic Regression achieved higher mean performance than Random Forest across the reported metrics in this experiment. Balanced accuracy and macro F1 are particularly useful because they account for performance across classes rather than allowing larger classes to dominate the assessment.

These results describe internal cross-validation performance only. They do not establish clinical validity or guarantee performance on data from other institutions or measurement platforms.

## Dashboard

The project includes a dashboard implemented in `app/dashboard.py`.

The dashboard is intended to make the model's analysis outputs easier to inspect and interpret. Its current implementation should be treated as a research interface, not a clinical decision-support system.

The dashboard is built with Streamlit. It covers the dataset overview, patient-grouped cross-validation, out-of-fold evaluation, feature selection, subtype-level performance, gene explainability, an individual sample explorer and the GSE96058 external-validation results. To run it, use `python -m streamlit run app/dashboard.py`.

## External Validation

The final fitted Logistic Regression pipeline (`models/candidate/explainable_logistic_regression.joblib`, trained on TCGA only) was evaluated **without refitting** on **GSE96058**, an independent population-based Swedish cohort (SCAN-B) profiled by Illumina RNA-seq.

Script: `src/external_validation_gse96058.py` · Outputs: `reports/external_validation/GSE96058/`

### Choice of dataset

**GSE115577** was inspected first but not used: it is Affymetrix microarray data, so applying an RNA-seq-trained model to it would not be a defensible external validation. **GSE96058** uses RNA-seq and supplies PAM50 subtype labels for every sample, so it was selected.

### Validation checks

| Check | Result |
|---|---|
| Expression measurements | `GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz`: 30,865 genes, values log2(FPKM + 0.1) |
| Sample–label matching | All 3,409 expression columns matched one-to-one to GEO sample titles (0 unmatched either way) |
| Technical replicates | 136 replicate columns (`...repl`) excluded, so each tumour is counted once → **3,273 tumours** |
| Duplicate cases | 0 duplicated SCAN-B case identifiers among evaluated samples |
| Patient overlap / leakage | Independent cohorts (TCGA, USA vs SCAN-B, Sweden); 0 identifier overlap with the TCGA training manifest; model loaded from disk and never refitted; no GSE96058 labels used before scoring |
| Gene identifiers | Of the model's 500 selected genes, 470 matched by exact symbol and 21 outdated TCGA symbols were resolved through unique HGNC previous-symbol entries (e.g. ORC1L → ORC1, CTPS → CTPS1). 9 genes were unavailable, mostly LOC/FLJ/non-coding loci, and were set to the cohort mean (z = 0) |
| Missing values | 0 missing expression values in the matched genes |
| Platform compatibility | Both cohorts use Illumina RNA-seq (GSE96058: 2,969 HiSeq 2000, 304 NextSeq 500), but quantification differs: TCGA uses log2(RSEM + 1) and GSE96058 uses log2(FPKM + 0.1) |

**Harmonisation (primary analysis):** each model gene was z-scored within GSE96058 using unlabelled cohort statistics. In effect, the TCGA scaling step is replaced by GSE96058's own mean and standard deviation. The fitted classifier coefficients are unchanged. Two sensitivity analyses are also reported: exact-symbol matching only, and the unchanged pipeline applied to the raw GSE96058 scale.

### Results

Reference subtype distribution: LumA 1,657 · LumB 729 · Basal 339 · Her2 327 · Normal 221.

| Metric | Primary: cohort-standardised | Exact symbols only | Raw scale (no harmonisation) |
|---|---:|---:|---:|
| Accuracy | **0.852** (0.840–0.864) | 0.849 (0.837–0.860) | 0.538 (0.533–0.544) |
| Balanced accuracy | **0.811** (0.793–0.830) | 0.804 (0.786–0.822) | 0.283 (0.270–0.297) |
| Macro F1 | **0.814** (0.797–0.830) | 0.809 (0.793–0.826) | 0.228 (0.215–0.241) |
| Weighted F1 | **0.853** (0.841–0.865) | 0.850 (0.838–0.861) | 0.413 (0.406–0.421) |

The brackets show 95% confidence intervals from 1,000 stratified bootstrap resamples.

**Per-subtype results (primary analysis):**

| Subtype | Precision | Recall | F1 | n |
|---|---:|---:|---:|---:|
| Basal | 0.952 | 0.879 | 0.914 | 339 |
| Her2 | 0.902 | 0.731 | 0.807 | 327 |
| LumA | 0.867 | 0.931 | 0.898 | 1,657 |
| LumB | 0.894 | 0.738 | 0.808 | 729 |
| Normal | 0.548 | 0.778 | 0.643 | 221 |

By instrument, macro F1 was 0.811 on HiSeq 2000 (n = 2,969) and 0.841 on NextSeq 500 (n = 304).

### Interpretation

- The model transferred to an independent RNA-seq cohort with a moderate drop from internal cross-validation: macro F1 0.916 → 0.814 and accuracy 0.917 → 0.852.
- The main errors match the internal analysis: LumB is often predicted as LumA (170 of 729), and Normal-like has low precision. In particular, 88 LumA and 34 Basal tumours were predicted as Normal-like.
- Without scale harmonisation the model is not usable. It predicted no Basal tumours and almost everything as LumA or Normal. Cross-platform preprocessing is therefore an essential part of the method, not an optional step.
- Within-cohort standardisation uses the whole cohort's unlabelled gene distribution. It assumes a broadly similar subtype mix to TCGA, so it is not applicable to single new samples as-is.
- The reference labels are PAM50 calls produced by the GSE96058 submitters, not an independent ground truth. These results measure agreement with another PAM50 classifier, not clinical accuracy.

To reproduce, extract `data/external.zip` and download the expression file and the HGNC symbol table (see [Running the Project](#running-the-project)), then run:

```powershell
python src/external_validation_gse96058.py
```

## Project Structure

The following is a simplified representation of the main project directories. Individual files may differ as development progresses.

```text
MyMedAI/
├── app/
│   └── dashboard.py
├── data/
│   ├── raw/
│   ├── processed/
│   ├── processed_candidate/
│   └── external/
│       ├── GSE115577/
│       ├── GSE96058/
│       └── HGNC/
├── models/
│   ├── baseline_logistic_regression.joblib
│   └── explainable_logistic_regression.joblib
├── reports/
│   ├── candidate/
│   └── external_validation/
│       └── GSE96058/
├── src/
├── .venv/
├── requirements.txt
└── README.md
```

The `.venv/` directory is a local Python environment and should not be committed to GitHub.

## Installation

### Requirements

- Windows, macOS, or Linux
- Python 3.11 (the current development environment uses Python 3.11)
- Git
- Python packages listed in `requirements.txt`

### Setup on Windows

Open PowerShell in the project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the pinned dependencies (tested with Python 3.11.9):

```powershell
python -m pip install -r requirements.txt
```

The saved models were created with scikit-learn 1.9.1. Use the same version when loading them.

## Running the Project

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

The datasets are stored as archives in `data/`. Extract them in place before running any script:

```powershell
Expand-Archive data\processed_candidate.zip -DestinationPath data
Expand-Archive data\external.zip -DestinationPath data
```

The GSE96058 expression file (~590 MB) and the HGNC symbol table are not included in the archives. Download them from their public sources:

```powershell
Invoke-WebRequest https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96058/suppl/GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz -OutFile data\external\GSE96058\GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz
New-Item -ItemType Directory -Force data\external\HGNC
Invoke-WebRequest https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt -OutFile data\external\HGNC\hgnc_complete_set.txt
```

Run the external validation (about 5 minutes; it streams the large expression file):

```powershell
python src/external_validation_gse96058.py
```

Launch the Streamlit dashboard. Section 11 shows the external-validation results:

```powershell
python -m streamlit run app/dashboard.py
```

Model retraining and evaluation should use the project's existing scripts and verified data paths. Do not retrain or overwrite saved models unless the experiment is intended to do so.

## Limitations

- The project is a research prototype, not a clinically validated medical device.
- Subtype labels depend on the source dataset and its annotation methodology.
- Multiple samples from a patient require grouped evaluation to avoid leakage.
- Internal cross-validation is not a substitute for independent external validation. External validation was performed on one cohort (GSE96058). Performance on other populations, platforms and laboratory protocols is unknown.
- External validation required within-cohort standardisation to reconcile RNA-seq quantification differences. The model is therefore not directly applicable to a single new sample without a suitable reference cohort.
- External reference labels are algorithmic PAM50 calls, so the reported results measure agreement between classifiers rather than agreement with clinical diagnosis.
- Differences in expression platforms and normalization can substantially affect model transferability.
- Selected genes are model features and should not automatically be interpreted as causal biomarkers.
- Treatment response, prognosis, and treatment recommendations are outside the scope of the current validated functionality.

## Reproducibility

For reproducible experiments:

- Record the Python and package versions.
- Keep patient grouping and random seeds consistent.
- Preserve the original dataset provenance and preprocessing steps.
- Store evaluation metrics and class-level results.
- Avoid committing raw data or sensitive information without checking the relevant data-use terms.
- Record any changes to feature selection, model configuration, or validation methodology.

Saved model files may depend on specific versions of scikit-learn and other libraries. Use a tested dependency specification when loading them in a fresh environment.

## Ethical Considerations

Medical AI research requires careful handling of uncertainty, dataset bias, class imbalance, and generalizability. Results from public datasets may not transfer to different populations, institutions, or clinical settings.

MyMedAI should be used for educational exploration and research methodology development only. Any future clinical application would require appropriate independent validation, clinical review, regulatory assessment, and evaluation of safety and fairness.

## References

1. **The Cancer Genome Atlas (TCGA).** National Cancer Institute.  
   https://www.cancer.gov/ccg/research/genome-sequencing/tcga

2. **Gene Expression Omnibus (GEO).** National Center for Biotechnology Information.  
   https://www.ncbi.nlm.nih.gov/geo/

3. **GSE115577.** Tumor and tumour-adjacent gene expression in the Nurses' Health Study cohorts.  
   https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115577

4. **GSE96058.** Brueffer C, et al. Clinical value of RNA sequencing–based classifiers for prediction of the five conventional breast cancer biomarkers: a report from the population-based multicenter Sweden Cancerome Analysis Network—Breast Initiative. *JCO Precision Oncology* 2018.  
   https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058

5. **HGNC.** HUGO Gene Nomenclature Committee complete gene set (used to resolve previous gene symbols).  
   https://www.genenames.org/

## Author

**My Med — Breast Cancer Molecular Subtype Classification**

Developed as an educational and research project exploring machine learning, gene expression analysis, and responsible evaluation of medical AI systems.
 For queries, Please open an issue in the project repository.
