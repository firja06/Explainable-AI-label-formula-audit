from pathlib import Path
import os, json, shutil, zipfile, textwrap, platform, sys
import pandas as pd
import numpy as np
import sklearn, scipy, imblearn, xgboost, lightgbm, catboost, matplotlib

WORK=Path('/mnt/data/JAIC_Tahap2_Work')
PKG=Path('/mnt/data/JAIC_Tahap2_Paket')
if PKG.exists(): shutil.rmtree(PKG)
PKG.mkdir(parents=True)
# Verify repeated CV complete
for ds in ['300_data','1100_data','3000_data']:
    p=WORK/f'{ds}_repeated_cv_raw_50_splits.csv'
    if not p.exists(): raise FileNotFoundError(p)
    x=pd.read_csv(p)
    counts=x.groupby('Model').size()
    if len(x)!=550 or x.Model.nunique()!=11 or not (counts==50).all():
        raise RuntimeError(f'CV incomplete for {ds}: rows={len(x)}, models={x.Model.nunique()}, counts={counts.to_dict()}')
    if x[['Accuracy','Macro_F1','Balanced_Accuracy']].isna().any().any(): raise RuntimeError(f'Missing CV metric in {ds}')

# verify holdout vs all-16 ablation are byte-level numerically identical
hold=pd.read_csv(WORK/'holdout_recomputed_current_environment.csv')
abl=pd.read_csv(WORK/'ablation_3000_complete.csv')
ha=hold[hold.Dataset=='3000_data'].copy()
aa=abl[abl.Condition=='All_16_features'].copy()
metrics=['Accuracy','Macro_F1','Balanced_Accuracy','Macro_Precision','Macro_Recall']
merged=ha.merge(aa,on='Model',suffixes=('_holdout','_ablation'),validate='one_to_one')
max_delta=max((merged[f'{m}_holdout']-merged[f'{m}_ablation']).abs().max() for m in metrics)
if max_delta>1e-12: raise RuntimeError(f'Holdout vs All_16 ablation mismatch: {max_delta}')

# Copy all Stage 2 outputs except checkpoint variants/logs duplicated in final package
for p in WORK.iterdir():
    if not p.is_file(): continue
    if p.name.endswith('_checkpoint.csv') or p.name.endswith('_checkpoint.csv') or p.name.endswith('_checkpoint.csv'):
        continue
    if p.name.endswith('.log'):
        continue
    shutil.copy2(p,PKG/p.name)
# Explicit stable names for key main tables
shutil.copy2(WORK/'ablation_3000_complete.csv',PKG/'ablation_3000.csv')
baseline=hold[hold.Model.isin(['Majority Dummy','Logistic Regression (no ROS, C=1.0)','Logistic Regression (with ROS, C=1.0)','Logistic Regression (no ROS, C=100.0)'])].copy()
baseline.to_csv(PKG/'baseline_holdout_recomputed.csv',index=False)

# environment & configuration provenance
versions={
 'python':sys.version,
 'platform':platform.platform(),
 'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__,'scipy':scipy.__version__,
 'imbalanced_learn':imblearn.__version__,'xgboost':xgboost.__version__,'lightgbm':lightgbm.__version__,
 'catboost':catboost.__version__,'matplotlib':matplotlib.__version__,
 'random_state':42,'test_size':0.20,'stratify':True,
 'repeated_cv':{'type':'RepeatedStratifiedKFold','n_splits':5,'n_repeats':10,'n_splits_total':50,'random_state':42},
 'models':['Majority Dummy','Logistic Regression (no ROS, C=1.0)','Logistic Regression (with ROS, C=1.0)','Logistic Regression (no ROS, C=100.0)','Random Forest','Extra Trees','XGBoost','LightGBM','CatBoost','Soft Voting','Stacking Ensemble'],
 'encodings':{'300_data':'utf-8','1100_data':'utf-8','3000_data':'cp1252'},
 'nemenyi_implementation':'Direct formula using scipy.stats.studentized_range; scikit_posthocs was not installed.',
 'repeat_cv_independence_note':'Repeated CV folds overlap across repeats; nominal t intervals and Friedman/Nemenyi p-values should be interpreted cautiously and not as independent-sample inference.'
}
(PKG/'environment_and_configuration_stage2.json').write_text(json.dumps(versions,ensure_ascii=False,indent=2),encoding='utf-8')

# Detailed human-readable report
readme='''JAIC — TAHAP 2: STATISTIK, REPRODUKSI HOLDOUT, ABLATION, DAN FIGURE 1\n\nSTATUS\nTahap 2 selesai dijalankan di environment Python yang tercantum pada environment_and_configuration_stage2.json. Tiga CSV sumber tetap tidak dimodifikasi.\n\nDESAIN EKSPERIMEN\n- Dataset dianalisis secara terpisah: 300, 1.100, dan 3.000 records.\n- Holdout split identik: train_test_split(test_size=0.20, random_state=42, stratify=y).\n- Repeated CV hanya pada training split 80%: RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42), total 50 split evaluasi/model/dataset.\n- Model: Majority Dummy; Logistic Regression no ROS C=1; Logistic Regression with ROS C=1; Logistic Regression no ROS C=100; Random Forest; Extra Trees; XGBoost; LightGBM; CatBoost; Soft Voting; Stacking Ensemble.\n- Preprocessing mengikuti notebook: median imputation + StandardScaler untuk numerik; most-frequent imputation + OneHotEncoder untuk kategorikal; VarianceThreshold; RandomOverSampler hanya untuk pipeline yang memakai ROS. Semua tahap fit berada di dalam ImbPipeline.\n- ROS hanya di data training dari masing-masing fold. Validation fold dan holdout tidak pernah di-oversample.\n- Tabel holdout 7 model + 4 baseline + Tuned Stacking dihitung ulang pada environment yang sama. Tuned Stacking menggunakan Best_Params yang tersimpan di hasil Tahap 1 dan dipasang ulang di environment ini.\n- Ablation dataset 3.000 memuat 16 fitur keseluruhan, 8 fitur komponen rumus, dan 8 fitur non-rumus. Setiap kondisi memuat 4 baseline + 7 model utama.\n\nFILE UTAMA\n- holdout_recomputed_current_environment.csv: hasil holdout 12 konfigurasi per dataset (4 baseline + 7 model + Tuned Stacking).\n- baseline_holdout_recomputed.csv: subset empat baseline holdout.\n- perbandingan_env_colab_vs_repro.csv: membandingkan hasil reproduksi saat ini dengan hasil Colab/arsip Tahap 1. Untuk baseline yang tidak tersimpan di arsip Colab, sumber pembanding ditandai secara eksplisit.\n- ablation_3000.csv: tabel ablation lengkap 33 baris (11 model × 3 kondisi).\n- *_repeated_cv_raw_50_splits.csv: skor mentah 50 split untuk 11 model pada setiap dataset; metrik Accuracy, Macro_F1, Balanced_Accuracy. Setiap file berisi 550 baris.\n- repeated_cv_summary_ci95_all_datasets.csv: Mean, SD, nominal t-CI 95%, dan interval persentil empiris 2.5%-97.5%.\n- friedman_tests_all_datasets.csv: uji Friedman terpisah untuk Macro_F1 dan Balanced_Accuracy.\n- friedman_mean_ranks_all_datasets.csv: mean rank tiap model dan metrik. Rank 1 berarti skor lebih tinggi.\n- nemenyi_posthoc_all_datasets.csv: seluruh 55 pasangan model untuk setiap dataset × metrik.\n- Figure1_Pipeline_Revised.png: diagram metodologi 300 DPI.\n\nDEFINISI STATISTIK\n- T-CI: mean ± t_(0.975, n-1) × SD/sqrt(n), dengan n=50 skor split.\n- Empirical interval: kuantil 2.5% dan 97.5% dari 50 skor.\n- Friedman: model dibandingkan secara berpasangan pada split yang sama. Mean rank dihitung dari ranking skor per split (skor lebih tinggi memperoleh rank lebih baik).\n- Nemenyi dihitung langsung karena scikit-posthocs tidak tersedia. q = |mean-rank difference| / sqrt(k(k+1)/(6N)); p menggunakan scipy.stats.studentized_range.sf(sqrt(2)*q, k, infinity). CD = studentized-range critical value / sqrt(2) × sqrt(k(k+1)/(6N)). Alpha 0.05.\n\nCATATAN INFERENSI PENTING\nRepeated CV menghasilkan fold yang saling bergantung karena training set antar-repeat saling tumpang tindih. Karena itu, t-CI dan p-value Friedman/Nemenyi yang dihitung berdasarkan 50 resampling ini adalah ringkasan nominal/eksploratif; jangan menyebutnya sebagai interval atau uji dari 50 sampel independen. Keterbatasan ini wajib disebutkan pada bagian Limitations. Peringkat dengan selisih kecil tidak boleh disebut “terbaik” tanpa interpretasi uji post-hoc.\n\nTEMUAN AUDIT LABEL YANG RELEVAN\n- Dataset 3.000: Logistic Regression tanpa ROS C=100 mencapai 100% pada holdout dan mean CV Macro-F1 100%. Ablation pada 8 fitur komponen rumus tetap mendekati/menyamai 100%, sedangkan 8 fitur non-rumus turun tajam. Ini konsisten dengan temuan Tahap 1 bahwa target dapat direkonstruksi dari rumus fitur.\n- Dataset 300: model tidak menunjukkan performa layak untuk interpretasi faktor stres; sesuai arahan dosen, SHAP/PFI dataset ini jangan digunakan untuk menyimpulkan faktor stres.\n- Dataset 1.100: Logistic Regression juga kompetitif. Audit label masih harus dibahas berdasarkan asal-usul dataset dan korelasi fitur, bukan menganggapnya memakai rumus eksak tanpa bukti.\n\nKONSISTENSI HOLDOUT DAN ABLATION\nPemeriksaan final menghasilkan selisih absolut maksimum 0 antara tabel holdout dataset 3.000 dan kondisi All_16_features untuk seluruh 11 model pada Accuracy, Macro-F1, Balanced Accuracy, Macro Precision, dan Macro Recall. Tidak ada angka bentrok antara Tabel Holdout dan Tabel Ablation dalam environment Tahap 2.\n\nFIGURE 1\nClass balancing dilakukan setelah initial split dan hanya pada bagian training di dalam masing-masing fold CV melalui ImbPipeline. Holdout dan validation fold tidak di-oversample.\n'''
(PKG/'README_TAHAP2.txt').write_text(readme,encoding='utf-8')

# Include archived Stage 1 outputs. Rename the old partial ablation to avoid confusion.
archive=PKG/'Tahap1_Archive'
archive.mkdir()
source=Path('/mnt/data/JAIC_Tahap1_Hasil_Audit')
for p in source.iterdir():
    if p.is_file():
        dest='ablation_3000_before_stage2_completion.csv' if p.name=='ablation_3000.csv' else p.name
        shutil.copy2(p,archive/dest)
# Include scripts and concise execution logs for audit/reproducibility.
scripts=PKG/'Reproducibility_Scripts'; scripts.mkdir()
for f in ['run_stage2.py','run_stage2_cv.py','create_figure1.py','finalize_stage2.py']:
    p=Path('/mnt/data')/f
    if p.exists(): shutil.copy2(p,scripts/p.name)
logs=PKG/'Execution_Logs'; logs.mkdir()
for f in ['stage2_holdout_ablation.log','stage2_repeated_cv.log']:
    p=WORK/f
    if p.exists(): shutil.copy2(p,logs/p.name)

# Verify all package content and zip
zip_path=Path('/mnt/data/JAIC_Tahap2_Statistik_dan_Figure1.zip')
if zip_path.exists(): zip_path.unlink()
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
    for p in PKG.rglob('*'):
        if p.is_file(): z.write(p,p.relative_to(PKG.parent))
# package manifest
with zipfile.ZipFile(zip_path) as z:
    bad=z.testzip()
    if bad: raise RuntimeError(f'ZIP integrity failed: {bad}')
    print('ZIP_ENTRIES',len(z.namelist()))
print('MAX_DELTA_HOLDOUT_ALL16',max_delta)
print('ZIP',zip_path,zip_path.stat().st_size)
print('PACKAGE_FILES',len([p for p in PKG.rglob('*') if p.is_file()]))
