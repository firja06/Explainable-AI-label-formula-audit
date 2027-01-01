# Data sources

Download the cited versions from their providers. Keep the original CSV contents and headers, including any unusual characters. Opening and resaving in a spreadsheet can change encodings, timestamps or line endings.

| Records | Original file | Target | Encoding | Source |
| ---: | --- | --- | --- | --- |
| 300 | Data_cleaned.csv | Current_stress_level | UTF-8 with optional BOM | [Mendeley Data v2](https://doi.org/10.17632/srd3wmjd4r.2) |
| 1,100 | StressLevelDataset.csv | stress_level | UTF-8 | [Kaggle](https://www.kaggle.com/datasets/rxnach/student-stress-factors-a-comprehensive-analysis) |
| 3,000 | raw_google_form_export.csv | Stress_Level | Windows-1252 | [Mendeley Data v1](https://doi.org/10.17632/rc5htd5dfr.1) |

Upload one copy of each CSV to the Colab session. Section 05 checks SHA-256 against the [audit](../results/dataset_audit.csv). If a hash differs, check the provider version and file format before proceeding. Positional split indices only apply to the original row order. Respect the providers' access and redistribution terms.
