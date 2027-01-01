REPRODUCIBILITY SCRIPTS — JAIC STAGE 2

Scripts in this directory:
- `run_stage2.py`: load and audit all three datasets; run 80:20 holdout, four baselines, seven main models, tuned Stacking using saved Stage 1 Best_Params, and the complete 3-way ablation.
- `run_stage2_cv.py`: run 5-fold × 10-repeat stratified CV on the 80% training split and save raw scores.
- `recompute_stats_from_raw.py`: regenerate summaries, nominal CIs, Friedman tests, mean ranks, and Nemenyi pairwise comparisons directly from persisted raw repeated-CV CSV files.
- `create_figure1.py`: render the revised 300-DPI pipeline diagram.
- `run_stage2_explainability.py`, `run_stage2_explainability_followup.py`, and `run_kernel_shap_3000_limited.py`: SHAP/PFI explainability reruns and the reduced-budget 3,000-record Kernel SHAP run.
- `explainability_manifest.py`: records explainability protocol / environment.
- `finalize_stage2.py`: package and validate Stage 2 outputs.

INPUT PATHS
The scripts currently use `/mnt/data` paths by design. They expect the following files to be placed directly under `/mnt/data`: `Data_cleaned(5).csv`, `StressLevelDataset(4).csv`, `raw_google_form_export(5).csv`; they also expect the archived Stage 1 tuning outputs at `/mnt/data/JAIC_Tahap1_Hasil_Audit/`. The matching input CSVs and archive are included in this package. Output working directory is `/mnt/data/JAIC_Tahap2_Work/`.

TUNED STACKING PROVENANCE
The three dataset-specific `*_data_hasil_tuning.csv` files in `JAIC_Tahap1_Hasil_Audit/` contain the previously saved Best_Params. Stage 2 holdout refits the tuned Stacking configuration using those values. The tuning search was not rerun in Stage 2.

INFERENCE CAUTION
The 50 repeated-CV splits are overlapping/dependent resamples. Resulting t-CIs, Friedman, and Nemenyi outputs are nominal/exploratory and must not be described as independent-sample inferential evidence.
