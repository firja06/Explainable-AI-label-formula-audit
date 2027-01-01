import os,re,json,time,math,platform,warnings,itertools,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats
from scipy.stats import rankdata,t as student_t,studentized_range
import sklearn,scipy
from sklearn.base import clone,BaseEstimator,ClassifierMixin
from sklearn.model_selection import train_test_split,RepeatedStratifiedKFold,StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler,LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,VotingClassifier,StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score,precision_score,recall_score
from sklearn.utils.validation import check_is_fitted
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
warnings.filterwarnings('ignore')
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[var]='1'
OUT=Path('/mnt/data/JAIC_Tahap2_Work'); OUT.mkdir(exist_ok=True)
SEED=42; TEST_SIZE=.20; N_SPLITS=5; N_REPEATS=10
FILES={'300_data':'/mnt/data/Data_cleaned(5).csv','1100_data':'/mnt/data/StressLevelDataset(4).csv','3000_data':'/mnt/data/raw_google_form_export(5).csv'}
TARGETS={'300_data':'Current_stress_level','1100_data':'stress_level','3000_data':'Stress_Level'}
DROP={'300_data':['Q_Number','Impact_of_stress_on_academic_performance','Skipped_class_due_to_poor_sleep_or_stress'],'1100_data':[],'3000_data':['Timestamp','Stress_Score']}
FORMULA_FEATURES=['Exam_Frequency','Assignment_Load','Social_Media_Use','Screen_Time','Anxiety_Level','Sleep_Hours','Family_Support','Physical_Exercise']
NONFORMULA_FEATURES=['Age','Gender','Study_Hours','Class_Attendance','Tuition','Family_Income_Level','Peer_Pressure','University_Type']
ALL_16=['Age','Gender','Study_Hours','Class_Attendance','Tuition','Exam_Frequency','Assignment_Load','Sleep_Hours','Physical_Exercise','Social_Media_Use','Screen_Time','Family_Income_Level','Peer_Pressure','Family_Support','Anxiety_Level','University_Type']

def clean_column_name(col):
    s=str(col).splitlines()[0].strip(); s=re.sub(r'^\s*\d+\s*\.\s*','',s); s=re.split(r'\s*\(',s,maxsplit=1)[0].strip(); s=re.split(r'\s*\[',s,maxsplit=1)[0].strip(); s=s.replace('ï¿½',''); s=re.sub(r'[^A-Za-z0-9]+','_',s); return re.sub(r'_+','_',s).strip('_')
def load_prepare(name,path):
    enc='cp1252' if name=='3000_data' else 'utf-8'; df=pd.read_csv(path,encoding=enc,low_memory=False); shape=df.shape; df.columns=[clean_column_name(c) for c in df.columns]
    if df.columns.duplicated().any(): raise ValueError(f'Duplicate columns {name}')
    target=TARGETS[name]
    for c in DROP[name]:
        if c not in df.columns: raise KeyError(f'{name}: missing {c}')
    if target not in df: raise KeyError(f'{name}: missing target {target}')
    w=df.dropna(subset=[target]).copy(); X=w.drop(columns=[target]+DROP[name]).copy()
    for col in X.select_dtypes(include=['object','string']).columns:
        o=X[col]; cand=pd.to_numeric(o.astype('string').str.strip(),errors='coerce'); denom=o.notna().sum(); ratio=cand.notna().sum()/denom if denom else 0
        if ratio>=.90: X[col]=cand
    nc=X.select_dtypes(include=['number']).columns
    if len(nc): X.loc[:,nc]=X.loc[:,nc].replace([np.inf,-np.inf],np.nan)
    yt=w[target].astype(str).str.strip()
    if yt.eq('').any(): raise ValueError(f'blank target in {name}')
    le=LabelEncoder(); y=pd.Series(le.fit_transform(yt),index=X.index,name=target)
    return df,X,y,le,shape,enc
class CatBoostSklearnAdapter(ClassifierMixin,BaseEstimator):
    def __init__(self,iterations=100,depth=5,learning_rate=.05,loss_function='MultiClass',verbose=False,allow_writing_files=False,random_seed=SEED,thread_count=1,l2_leaf_reg=3):
        self.iterations=iterations; self.depth=depth; self.learning_rate=learning_rate; self.loss_function=loss_function; self.verbose=verbose; self.allow_writing_files=allow_writing_files; self.random_seed=random_seed; self.thread_count=thread_count; self.l2_leaf_reg=l2_leaf_reg
    def fit(self,X,y):
        self.model_=CatBoostClassifier(iterations=self.iterations,depth=self.depth,learning_rate=self.learning_rate,loss_function=self.loss_function,verbose=self.verbose,allow_writing_files=self.allow_writing_files,random_seed=self.random_seed,thread_count=self.thread_count,l2_leaf_reg=self.l2_leaf_reg); self.model_.fit(X,y); self.classes_=np.asarray(self.model_.classes_); return self
    def predict(self,X): check_is_fitted(self,'model_'); return np.asarray(self.model_.predict(X)).ravel()
    def predict_proba(self,X): check_is_fitted(self,'model_'); return self.model_.predict_proba(X)
def make_ohe():
    try:return OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    except TypeError:return OneHotEncoder(handle_unknown='ignore',sparse=False)
def make_prep(X):
    nums=X.select_dtypes(include=['number','bool']).columns.tolist(); cats=[c for c in X.columns if c not in nums]; trs=[]
    if nums: trs.append(('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),nums))
    if cats: trs.append(('categorical',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',make_ohe())]),cats))
    return ColumnTransformer(trs,remainder='drop',verbose_feature_names_out=False)
def pipe(X,clf,ros=True):
    st=[('preprocess',make_prep(X)),('remove_constant',VarianceThreshold(0.0))]
    if ros: st.append(('oversample',RandomOverSampler(random_state=SEED)))
    st.append(('clf',clf)); return ImbPipeline(st)
def build_models(X,y):
    n=int(pd.Series(y).nunique())
    rf=RandomForestClassifier(n_estimators=120,max_features='sqrt',min_samples_leaf=2,random_state=SEED,n_jobs=1,class_weight=None)
    et=ExtraTreesClassifier(n_estimators=120,max_features='sqrt',min_samples_leaf=2,random_state=SEED,n_jobs=1,class_weight=None)
    xgb=XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.05,subsample=.85,colsample_bytree=.85,reg_lambda=2,objective='multi:softprob',eval_metric='mlogloss',num_class=n,random_state=SEED,n_jobs=1,verbosity=0,tree_method='hist')
    lgb=LGBMClassifier(n_estimators=100,learning_rate=.05,num_leaves=15,min_child_samples=15,objective='multiclass',num_class=n,verbosity=-1,random_state=SEED,n_jobs=1)
    cat=CatBoostSklearnAdapter(iterations=100,depth=5,learning_rate=.05,loss_function='MultiClass',verbose=False,allow_writing_files=False,random_seed=SEED,thread_count=1)
    rp=pipe(X,rf,True); ep=pipe(X,et,True); xp=pipe(X,xgb,True); lp=pipe(X,lgb,True); cp=pipe(X,cat,True)
    vot=VotingClassifier(estimators=[('extra_trees',clone(ep)),('lightgbm',clone(lp)),('catboost',clone(cp))],voting='soft',n_jobs=1)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    stk=StackingClassifier(estimators=[('random_forest',clone(rp)),('xgboost',clone(xp)),('catboost',clone(cp))],final_estimator=LogisticRegression(max_iter=3000,class_weight='balanced'),cv=cv,stack_method='predict_proba',passthrough=False,n_jobs=1)
    return {'Random Forest':rp,'Extra Trees':ep,'XGBoost':xp,'LightGBM':lp,'CatBoost':cp,'Soft Voting':vot,'Stacking Ensemble':stk}
BASE=['Majority Dummy','Logistic Regression (no ROS, C=1.0)','Logistic Regression (with ROS, C=1.0)','Logistic Regression (no ROS, C=100.0)']
ORDER=BASE+['Random Forest','Extra Trees','XGBoost','LightGBM','CatBoost','Soft Voting','Stacking Ensemble']
def baselines(X):return {'Majority Dummy':DummyClassifier(strategy='most_frequent'),'Logistic Regression (no ROS, C=1.0)':pipe(X,LogisticRegression(C=1.,max_iter=5000),False),'Logistic Regression (with ROS, C=1.0)':pipe(X,LogisticRegression(C=1.,max_iter=5000),True),'Logistic Regression (no ROS, C=100.0)':pipe(X,LogisticRegression(C=100.,max_iter=5000),False)}
def mets(y,p):return {'Accuracy':accuracy_score(y,p),'Macro_F1':f1_score(y,p,average='macro',zero_division=0),'Balanced_Accuracy':balanced_accuracy_score(y,p),'Macro_Precision':precision_score(y,p,average='macro',zero_division=0),'Macro_Recall':recall_score(y,p,average='macro',zero_division=0)}
def bestparams(d):
    tab=pd.read_csv(Path('/mnt/data/JAIC_Tahap1_Hasil_Audit')/f'{d}_hasil_tuning.csv'); out={}
    for _,r in tab.iterrows():out[r['Model']]={k.replace('clf__',''):v for k,v in json.loads(r['Best_Params']).items()}
    return out
def tuned_stack(X,y,d):
    p=bestparams(d); nc=int(pd.Series(y).nunique())
    rf=RandomForestClassifier(random_state=SEED,n_jobs=1,class_weight=None,**p['Random Forest'])
    xgb=XGBClassifier(objective='multi:softprob',eval_metric='mlogloss',num_class=nc,random_state=SEED,n_jobs=1,verbosity=0,tree_method='hist',**p['XGBoost'])
    cat=CatBoostSklearnAdapter(verbose=False,allow_writing_files=False,random_seed=SEED,thread_count=1,loss_function='MultiClass',**p['CatBoost'])
    rp=pipe(X,rf,True); xp=pipe(X,xgb,True); cp=pipe(X,cat,True)
    return StackingClassifier(estimators=[('random_forest_tuned',rp),('xgboost_tuned',xp),('catboost_tuned',cp)],final_estimator=LogisticRegression(max_iter=3000,class_weight='balanced'),cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED),stack_method='predict_proba',passthrough=False,n_jobs=1)
print('CV ENV',sys.version.split()[0],pd.__version__,np.__version__,sklearn.__version__,scipy.__version__,__import__('xgboost').__version__,__import__('lightgbm').__version__,__import__('catboost').__version__,flush=True)
prepared={}; splits={}
for d,p in FILES.items():
    df,X,y,le,shape,enc=load_prepare(d,p)
    xtr,xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    prepared[d]=(X,y,le); splits[d]={'X_train':xtr,'X_test':xte,'y_train':ytr,'y_test':yte}

all_summ=[]; all_ftests=[]; all_ranks=[]; all_nemenyi=[]
for d,(X,y,le) in prepared.items():
    xtr=splits[d]['X_train']; ytr=splits[d]['y_train']
    cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=42)
    splits50=list(cv.split(xtr,ytr))
    if len(splits50)!=50: raise AssertionError('Repeated CV should yield 50 splits')
    raw_path=OUT/f'{d}_repeated_cv_raw_checkpoint.csv'
    prior=pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    completed=set(prior.groupby('Model').size()[lambda z:z==50].index) if len(prior) else set()
    rows=prior.to_dict('records') if len(prior) else []
    ests={**baselines(xtr),**build_models(xtr,ytr)}
    print(f'\nREPEATED CV {d}: 11 models, 50 splits; already done={sorted(completed)}',flush=True)
    for model_name in ORDER:
        if model_name in completed:
            print('  SKIP complete',model_name,flush=True); continue
        est=ests[model_name]; print('  START',model_name,flush=True)
        model_rows=[]; t0=time.time()
        for ix,(itr,iva) in enumerate(splits50):
            xxtr=xtr.iloc[itr]; xxva=xtr.iloc[iva]; yytr=ytr.iloc[itr]; yyva=ytr.iloc[iva]
            fitted=clone(est); fitted.fit(xxtr,yytr); pred=np.asarray(fitted.predict(xxva)).ravel()
            mm=mets(yyva,pred)
            model_rows.append({'Dataset':d,'Model':model_name,'Split_ID':ix+1,'Repeat':ix//5+1,'Fold':ix%5+1,'Accuracy':mm['Accuracy'],'Macro_F1':mm['Macro_F1'],'Balanced_Accuracy':mm['Balanced_Accuracy']})
            if (ix+1)%10==0: print(f'    {ix+1}/50 completed',flush=True)
        rows=[r for r in rows if r['Model']!=model_name]+model_rows
        pd.DataFrame(rows).sort_values(['Model','Split_ID']).to_csv(raw_path,index=False)
        print('  DONE',model_name,'elapsed',round(time.time()-t0,1),'sec',flush=True)
    raw=pd.DataFrame(rows).sort_values(['Model','Split_ID']).reset_index(drop=True)
    if not all((raw[raw.Model==m].shape[0]==50) for m in ORDER):
        raise RuntimeError(f'Incomplete 50 split raw scores for {d}. Counts={raw.groupby("Model").size().to_dict()}')
    raw.to_csv(OUT/f'{d}_repeated_cv_raw_50_splits.csv',index=False)
    # summary + two forms of interval
    sr=[]
    for model_name in ORDER:
        for metric in ['Accuracy','Macro_F1','Balanced_Accuracy']:
            a=raw.loc[raw.Model==model_name,metric].to_numpy(float); n=len(a); mean=float(a.mean()); sd=float(a.std(ddof=1)); q=float(student_t.ppf(.975,n-1)); half=q*sd/math.sqrt(n)
            sr.append({'Dataset':d,'Model':model_name,'Metric':metric,'N':n,'Mean':mean,'SD':sd,'T_CI95_Lower':mean-half,'T_CI95_Upper':mean+half,'Empirical_P2_5':float(np.quantile(a,.025)),'Empirical_P97_5':float(np.quantile(a,.975))})
    summ=pd.DataFrame(sr); summ.to_csv(OUT/f'{d}_repeated_cv_summary_ci95.csv',index=False); all_summ.append(summ)
    # matrices by model in identical Split_ID order
    for metric in ['Macro_F1','Balanced_Accuracy']:
        mat=np.column_stack([raw[raw.Model==m].sort_values('Split_ID')[metric].to_numpy(float) for m in ORDER])
        fr=stats.friedmanchisquare(*[mat[:,j] for j in range(mat.shape[1])])
        ranks=np.vstack([rankdata(-row,method='average') for row in mat]); mr=ranks.mean(axis=0)
        N,k=mat.shape; denom=math.sqrt(k*(k+1)/(6*N)); qcrit=float(studentized_range.ppf(.95,k,np.inf)/math.sqrt(2)); cd=qcrit*denom
        all_ftests.append({'Dataset':d,'Metric':metric,'N_Blocks':N,'N_Models':k,'Friedman_Statistic':float(fr.statistic),'Friedman_P_Value':float(fr.pvalue),'Nemenyi_Critical_Difference_0_05':cd,'Nemenyi_q_critical':qcrit})
        for name,rnk in zip(ORDER,mr): all_ranks.append({'Dataset':d,'Metric':metric,'Model':name,'Mean_Rank':float(rnk),'N_Blocks':N,'N_Models':k})
        for i,j in itertools.combinations(range(k),2):
            diff=abs(float(mr[i]-mr[j])); qstat=diff/denom; pval=float(studentized_range.sf(qstat*math.sqrt(2),k,np.inf))
            all_nemenyi.append({'Dataset':d,'Metric':metric,'Model_A':ORDER[i],'Model_B':ORDER[j],'Mean_Rank_A':float(mr[i]),'Mean_Rank_B':float(mr[j]),'Absolute_Mean_Rank_Difference':diff,'Nemenyi_q':qstat,'P_Value':pval,'Critical_Difference':cd,'Significant_Alpha_0_05':bool(diff>cd)})
    # persist cumulative checkpoint after each dataset
    pd.concat(all_summ,ignore_index=True).to_csv(OUT/'repeated_cv_summary_ci95_checkpoint.csv',index=False)
    pd.DataFrame(all_ftests).to_csv(OUT/'friedman_tests_checkpoint.csv',index=False)
    pd.DataFrame(all_ranks).to_csv(OUT/'friedman_mean_ranks_checkpoint.csv',index=False)
    pd.DataFrame(all_nemenyi).to_csv(OUT/'nemenyi_posthoc_checkpoint.csv',index=False)
    print('DATASET CV COMPLETE',d,flush=True)

pd.concat(all_summ,ignore_index=True).to_csv(OUT/'repeated_cv_summary_ci95_all_datasets.csv',index=False)
pd.DataFrame(all_ftests).to_csv(OUT/'friedman_tests_all_datasets.csv',index=False)
pd.DataFrame(all_ranks).to_csv(OUT/'friedman_mean_ranks_all_datasets.csv',index=False)
pd.DataFrame(all_nemenyi).to_csv(OUT/'nemenyi_posthoc_all_datasets.csv',index=False)
print('ALL REPEATED CV AND STATISTICS COMPLETED',flush=True)
