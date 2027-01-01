# Student Stress Label Audit

Research materials for *When Explainable AI Recovers the Label Formula: Student Stress Classification*.

The study asks whether a classifier can reproduce the rule behind a stress label. We evaluated three datasets separately. Only the 3,000-record dataset supplied both a numeric stress score and a categorical label. Its reconstructed rule matched all 600 held-out scores and labels. This agreement alone cannot establish that the models measure stress independently. The label construction procedures for the two smaller datasets remain unverified.

## Reproduce the analysis

1. Obtain the [three original CSV files](data/README.md). Keep the original bytes and row order.
2. [Open the notebook in Google Colab](https://colab.research.google.com/github/firja06/Explainable-AI-label-formula-audit/blob/main/notebooks/JAIC_Student_Stress_Label_Audit_Final.ipynb) or upload the [notebook](notebooks/JAIC_Student_Stress_Label_Audit_Final.ipynb) to a fresh CPU runtime. Section notes are in Indonesian.
3. In section 04 keep `FAST_MODE = False` for the reported design. Drive and checkpoint reuse are off by default. Set `USE_DRIVE = True` for persistent storage and `RESUME = True` only to resume a matching run. Use a private workspace for row-level outputs.
4. Select **Runtime → Run all** and upload all three files when prompted. Follow any dependency restart prompt and rerun from the beginning. Check section 31 for validation before collecting the ZIP in section 32. FAST runs are for debugging only.

The notebook checks compatible dependency ranges. [requirements.txt](requirements.txt) records the package versions observed in the original Python 3.13.18 run. See the [environment manifest](reproducibility/environment_manifest.json) for settings and input hashes. Versions, hardware and timing can vary between runtimes.

To check the published files offline, run `python verify.py` from a fresh checkout with Python 3.11 or later. It uses only the standard library and recalculates holdout accuracy and macro-F1 from the confusion matrices. It does not train models. The checksums cover the supplied files except the checksum list itself.

## Holdout results

| Dataset size | Test size | Tuned stacking accuracy | Macro-F1 |
| ---: | ---: | ---: | ---: |
| 300 | 60 | 23.33% | 22.04% |
| 1,100 | 220 | 88.18% | 88.17% |
| 3,000 | 600 | 92.33% | 91.26% |

[All holdout scores](results/holdout_results.csv) · [Confusion matrices](results/confusion_matrices.csv) · [Cross-validation](results/repeated_cv_summary.csv)

The stratified split used seed 42. Repeated five-fold cross-validation covered 11 configurations over ten repeats within each training partition. Four baselines and seven main classifiers yielded 1,650 split-level results. Tuned stacking was the twelfth holdout configuration. Random forest, XGBoost and CatBoost each used 15 search candidates per dataset with five-fold training CV and macro-F1 scoring. Oversampling, where used, was confined to training data.

Paired stratified bootstrap comparisons used 5,000 holdout resamples. Corrected resampled t-tests address dependence in repeated CV. Nominal CV intervals are descriptive. Friedman and Nemenyi results are exploratory. The holdout had been examined during earlier work, so this is a retrospective audit with no external validation.

## How the score was recovered

OLS used all 16 predictors in 2,400 training records. After rounding, eight predictors had nonzero coefficients. The intercept rounded to zero.

```text
S = Exam_Frequency + Assignment_Load + Social_Media_Use + Screen_Time
    + Anxiety_Level - Sleep_Hours - Family_Support - 2 * I(Physical_Exercise = Yes)
```

The indicator equals one for Yes and zero for No. The training thresholds were Low for S ≤ 10, Medium for 11–20 and High for S ≥ 21. Neither Stress_Score nor Timestamp entered the stress-level classifiers. The recovered relationship describes these records. It does not establish how the creator originally generated them.

Logistic regression without oversampling (C = 100) achieved 100.00% macro-F1 with all predictors and with the eight formula predictors alone. The other eight yielded 26.60%. Tuned stacking made 35 errors among 110 cases at scores 10, 11, 20 or 21 and 11 errors among the other 490 cases.

[Coefficients](results/formula_coefficients.csv) · [Verification](results/formula_verification.csv) · [Errors](results/error_analysis.csv) · [Ablation](results/ablation_results.csv)

![Holdout macro-F1 for three feature subsets](figures/Figure2_Ablation_3000.png)

## Feature explanations

Kernel SHAP explained tuned stacking on 80 held-out cases per eligible dataset with 40 training background cases, 300 samples and seeds 42–46. All five runs ranked the eight formula predictors in the top eight on the largest dataset. Linear SHAP for logistic regression aggregates signed contributions within each original feature before taking absolute values. Its log-odds values and Kernel SHAP probabilities have different units. Permutation importance measures the drop in macro-F1 over 30 shuffles per feature. These results describe model reliance and cannot establish causality.

No main classifier exceeded the 35.00% majority accuracy on the 300-record dataset. Explanations were limited to the other two datasets.

[SHAP stability](explainability/shap_stability.csv) · [Permutation importance](explainability/pfi_results.csv) · [Rank agreement](explainability/rank_agreement.csv)

## Files and provenance

- [Results](results/) contains aggregate audits, tuning, classification scores and statistical comparisons. Classification metrics are fractions in the raw score tables.
- [Figures](figures/) contains five original Colab plots. Filenames follow notebook numbering. Match plots to manuscript captions by content.
- [Reproducibility](reproducibility/) contains positional indices, configuration and the original FULL validation log. That log also refers to local run products excluded from this public subset.
- [Notebook](notebooks/) contains the cleaned source. The malformed last seed in section 04 was restored to 46 from the run manifest. Saved cell outputs were cleared and Drive and resume defaults disabled. The published results come from the archived FULL run. Section 30 uses historical values only for a post-run comparison.
- The public archive excludes original responses, case-level prediction files, private checkpoints and draft documents. Avoid uploading the complete runtime ZIP.

Use [CITATION.cff](CITATION.cff) to cite this research archive. Dataset terms are set by the original providers. No separate reuse license is granted here.
