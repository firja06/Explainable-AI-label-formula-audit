TAHAP 1 — PAKET HASIL AUDIT

Dataset terbaru diaudit dari unggahan: Data_cleaned(5).csv, StressLevelDataset(4).csv, raw_google_form_export(5).csv. CSV asli tidak dimodifikasi.

Baseline dan ablation dihitung ulang dengan split stratified 80:20, random_state=42. Preprocessing mengikuti struktur notebook: median imputation + StandardScaler untuk numerik; most-frequent imputation + OneHotEncoder untuk kategorikal; VarianceThreshold; RandomOverSampler (untuk model dengan oversampling) di dalam imblearn Pipeline.

Ablation dataset 3000 menggunakan 16 fitur; 8 fitur pembentuk rumus; dan 8 fitur di luar rumus. Seluruh tujuh model tersedia dan berhasil dijalankan pada lingkungan Python ini.

Notebook sebelumnya memiliki RepeatedStratifiedKFold 10 repeats × 5 folds = 50 evaluasi per model. Namun cell hanya menyimpan ringkasan mean dan SD; skor individual 50 split per model tidak disimpan ke variabel/berkas. Cell itu juga tidak mencatat Balanced Accuracy. Untuk CI 95%, Friedman, dan post-hoc Nemenyi yang dapat diaudit, Tahap 2 perlu menjalankan kembali Repeated CV sambil menyimpan seluruh skor tiap pengulangan dan metrik yang dibutuhkan.

Peringkat SHAP/PFI di paket ini diambil dari ZIP hasil eksperimen sebelumnya, bukan dihitung ulang selama Tahap 1. Interpretasinya harus dikaji ulang berdasarkan audit label.
