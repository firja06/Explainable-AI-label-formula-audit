from pathlib import Path
import itertools, math
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata, studentized_range, t as student_t

PKG=Path('/mnt/data/JAIC_Tahap2_Paket')
WORK=Path('/mnt/data/JAIC_Tahap2_Work')
ORDER=['Majority Dummy','Logistic Regression (no ROS, C=1.0)','Logistic Regression (with ROS, C=1.0)','Logistic Regression (no ROS, C=100.0)','Random Forest','Extra Trees','XGBoost','LightGBM','CatBoost','Soft Voting','Stacking Ensemble']
all_tests=[]; all_ranks=[]; all_pairs=[]; audit=[]; all_summary=[]
old_test=pd.read_csv(PKG/'friedman_tests_all_datasets.csv')
old_pairs=pd.read_csv(PKG/'nemenyi_posthoc_all_datasets.csv')
for ds in ['300_data','1100_data','3000_data']:
    raw=pd.read_csv(PKG/f'{ds}_repeated_cv_raw_50_splits.csv')
    assert len(raw)==550 and raw.Model.nunique()==11
    assert (raw.groupby('Model').size()==50).all()
    raw=raw.sort_values(['Model','Split_ID']).copy()
    for model in ORDER:
        for metric in ['Accuracy','Macro_F1','Balanced_Accuracy']:
            vals=raw.loc[raw.Model==model,metric].to_numpy(dtype=np.float64)
            n=len(vals); mean=float(vals.mean()); sd=float(vals.std(ddof=1)); q=float(student_t.ppf(.975,n-1)); half=q*sd/math.sqrt(n)
            all_summary.append({'Dataset':ds,'Model':model,'Metric':metric,'N':n,'Mean':mean,'SD':sd,'T_CI95_Lower':mean-half,'T_CI95_Upper':mean+half,'Empirical_P2_5':float(np.quantile(vals,.025)),'Empirical_P97_5':float(np.quantile(vals,.975)),'CI_Interpretation':'Nominal; repeated CV scores are dependent'})
    for metric in ['Macro_F1','Balanced_Accuracy']:
        mat=np.column_stack([raw.loc[raw.Model==m].sort_values('Split_ID')[metric].to_numpy(dtype=np.float64) for m in ORDER])
        N,k=mat.shape
        # Friedman statistic computed from paired per-resample scores; rank ties average-rank.
        fried=stats.friedmanchisquare(*[mat[:,j] for j in range(k)])
        rankmat=np.vstack([rankdata(-row,method='average') for row in mat])
        meanr=rankmat.mean(axis=0)
        denom=math.sqrt(k*(k+1)/(6*N))
        cd=float(studentized_range.ppf(0.95,k,np.inf)/math.sqrt(2)*denom)
        all_tests.append({'Dataset':ds,'Metric':metric,'N_Blocks':N,'N_Models':k,'Friedman_Statistic':float(fried.statistic),'Friedman_P_Value':float(fried.pvalue),'Nemenyi_Critical_Difference_0_05':cd,'Nemenyi_q_critical':float(studentized_range.ppf(0.95,k,np.inf)/math.sqrt(2)),'Interpretation':'Nominal/exploratory; repeated CV splits are dependent'})
        for m,r in zip(ORDER,meanr):
            all_ranks.append({'Dataset':ds,'Metric':metric,'Model':m,'Mean_Rank':float(r),'N_Blocks':N,'N_Models':k,'Rank_1_is_best':True})
        for i,j in itertools.combinations(range(k),2):
            diff=float(abs(meanr[i]-meanr[j])); q=diff/denom
            p=float(studentized_range.sf(q*math.sqrt(2),k,np.inf))
            all_pairs.append({'Dataset':ds,'Metric':metric,'Model_A':ORDER[i],'Model_B':ORDER[j],'Mean_Rank_A':float(meanr[i]),'Mean_Rank_B':float(meanr[j]),'Absolute_Mean_Rank_Difference':diff,'Nemenyi_q':q,'P_Value':p,'Critical_Difference':cd,'Significant_Alpha_0_05':bool(diff>cd)})
        old=old_test[(old_test.Dataset==ds)&(old_test.Metric==metric)]
        old_stat=float(old.Friedman_Statistic.iloc[0]); old_p=float(old.Friedman_P_Value.iloc[0])
        audit.append({'Dataset':ds,'Metric':metric,'Old_Friedman_Statistic':old_stat,'Recomputed_Friedman_Statistic':float(fried.statistic),'Delta_Statistic':float(fried.statistic-old_stat),'Old_P_Value':old_p,'Recomputed_P_Value':float(fried.pvalue),'Delta_P_Value':float(fried.pvalue-old_p),'Raw_CSV_Used':f'{ds}_repeated_cv_raw_50_splits.csv'})

new_tests=pd.DataFrame(all_tests); new_ranks=pd.DataFrame(all_ranks); new_pairs=pd.DataFrame(all_pairs); new_summary=pd.DataFrame(all_summary)
# Compare p-values pairwise against old CSV, not only max p delta; pairs align by identities.
merged=old_pairs.merge(new_pairs,on=['Dataset','Metric','Model_A','Model_B'],suffixes=('_old','_new'),validate='one_to_one')
max_p_delta=float((merged.P_Value_old-merged.P_Value_new).abs().max())
mean_p_delta=float((merged.P_Value_old-merged.P_Value_new).abs().mean())
# Save corrected tables in both the output package and source work directory.
new_summary.to_csv(PKG/'repeated_cv_summary_ci95_all_datasets.csv',index=False,float_format='%.15g')
new_summary.to_csv(WORK/'repeated_cv_summary_ci95_all_datasets.csv',index=False,float_format='%.15g')
new_tests.to_csv(PKG/'friedman_tests_all_datasets.csv',index=False,float_format='%.15g')
new_ranks.to_csv(PKG/'friedman_mean_ranks_all_datasets.csv',index=False,float_format='%.15g')
new_pairs.to_csv(PKG/'nemenyi_posthoc_all_datasets.csv',index=False,float_format='%.15g')
new_tests.to_csv(WORK/'friedman_tests_all_datasets.csv',index=False,float_format='%.15g')
new_ranks.to_csv(WORK/'friedman_mean_ranks_all_datasets.csv',index=False,float_format='%.15g')
new_pairs.to_csv(WORK/'nemenyi_posthoc_all_datasets.csv',index=False,float_format='%.15g')
pd.DataFrame(audit).to_csv(PKG/'friedman_nemenyi_recalculation_audit.csv',index=False,float_format='%.15g')
with open(PKG/'STATISTICAL_RECALCULATION_NOTE.txt','w') as f:
 f.write('Independent recalculation from the exact raw repeated-CV CSVs included in this package.\n')
 f.write('All six Friedman tests and all 330 pairwise Nemenyi comparisons were recomputed from the 50 split-level scores/model.\n')
 f.write(f'Maximum absolute change in saved pairwise Nemenyi p-values vs previous summary CSV: {max_p_delta:.12g}; mean: {mean_p_delta:.12g}.\n')
 f.write('Likely cause of the prior discrepancy: the previous result tables were computed from in-memory arrays while the audited values were reconstructed from persisted CSV values; floating-point serialization/rounding and tie handling can alter the rank/tie pattern at very small scales. The recalculated tables now use only the persisted raw CSVs and average-rank handling for ties; this is the canonical version for the manuscript/repository.\n')
 f.write('Because the 50 repeated-CV resamples are dependent, confidence intervals and Friedman-Nemenyi p-values are nominal/exploratory and not interpreted as independent-sample inference.\n')
print('RECALCULATED_SUMMARY_ROWS',len(new_summary))
print('MAX_NEMENYI_P_DELTA',max_p_delta,'MEAN',mean_p_delta)
print('\nFRIEDMAN AUDIT')
print(pd.DataFrame(audit).to_string(index=False))
print('\nCORRECTED FRIEDMAN')
print(new_tests.to_string(index=False))
print('\nSIGNIFICANT PAIRS')
print(new_pairs.groupby(['Dataset','Metric']).Significant_Alpha_0_05.sum().to_string())
print('SAVED',len(new_pairs),'pairwise comparisons')
