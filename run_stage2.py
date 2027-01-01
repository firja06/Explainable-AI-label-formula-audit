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
print('VERSION',sys.version.split()[0],pd.__version__,np.__version__,sklearn.__version__,scipy.__version__,__import__('xgboost').__version__,__import__('lightgbm').__version__,__import__('catboost').__version__,flush=True)
frames={}; prepared={}; splits={}; src=[]; classes=[]
for d,p in FILES.items():
    df,X,y,le,shape,enc=load_prepare(d,p); frames[d]=df; prepared[d]=(X,y,le)
    xtr,xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y); splits[d]={'X_train':xtr,'X_test':xte,'y_train':ytr,'y_test':yte}
    src.append({'Dataset':d,'File':os.path.basename(p),'Encoding':enc,'Rows':shape[0],'Columns':shape[1],'Prepared_rows':len(X),'Features':X.shape[1],'Target':TARGETS[d]})
    for label,count in y.map(dict(enumerate(le.classes_))).value_counts().items():classes.append({'Dataset':d,'Class':str(label),'Count':int(count)})
pd.DataFrame(src).to_csv(OUT/'dataset_and_source_audit.csv',index=False); pd.DataFrame(classes).to_csv(OUT/'class_distribution_verified.csv',index=False)

# Re-run holdout in this exact environment for all models and comparators.
hrows=[]
for d,sp in splits.items():
    print('\nHOLDOUT',d,flush=True); Xtr,Xte,ytr,yte=sp['X_train'],sp['X_test'],sp['y_train'],sp['y_test']
    for name,est in {**baselines(Xtr),**build_models(Xtr,ytr)}.items():
        t0=time.time(); model=clone(est); model.fit(Xtr,ytr); pr=np.asarray(model.predict(Xte)).ravel(); hrows.append({'Dataset':d,'Model':name,'Source':'Recomputed current environment',**mets(yte,pr),'Fit_seconds':time.time()-t0}); print('  ',name,round(hrows[-1]['Accuracy'],4),round(hrows[-1]['Macro_F1'],4),flush=True)
    t0=time.time(); model=tuned_stack(Xtr,ytr,d); model.fit(Xtr,ytr); pr=np.asarray(model.predict(Xte)).ravel(); hrows.append({'Dataset':d,'Model':'Tuned Stacking (additional)','Source':'Recomputed current environment using Stage 1 Best_Params',**mets(yte,pr),'Fit_seconds':time.time()-t0}); print('  Tuned Stacking',round(hrows[-1]['Accuracy'],4),round(hrows[-1]['Macro_F1'],4),flush=True)
    pd.DataFrame(hrows).to_csv(OUT/'holdout_recomputed_checkpoint.csv',index=False)
hold=pd.DataFrame(hrows); hold.to_csv(OUT/'holdout_recomputed_current_environment.csv',index=False)

# Environment comparison with archived Colab ZIP outputs and existing Stage 1 baselines.
old=[]; root=Path('/mnt/data/JAIC_Tahap1_Hasil_Audit')
for d in FILES:
    for _,r in pd.read_csv(root/f'{d}_hasil_holdout_7_model.csv').iterrows():old.append({'Dataset':d,'Model':r['Model'],'Reference_Source':'Original Colab ZIP archived holdout','Reference_Accuracy':r['Accuracy'],'Reference_Macro_F1':r['Macro_F1'],'Reference_Balanced_Accuracy':r['Balanced_Accuracy']})
for _,r in pd.read_csv(root/'holdout_tuned_stacking_tambahan.csv').iterrows():old.append({'Dataset':r['Dataset'],'Model':'Tuned Stacking (additional)','Reference_Source':'Original Colab ZIP archived tuned Stacking','Reference_Accuracy':r['Accuracy'],'Reference_Macro_F1':r['Macro_F1'],'Reference_Balanced_Accuracy':r['Balanced_Accuracy']})
for _,r in pd.read_csv(root/'baseline_dummy_logistic.csv').iterrows():
    m='Majority Dummy' if r['Model']=='Majority Dummy' else ('Logistic Regression (no ROS, C=1.0)' if r['Oversampling']=='No' else 'Logistic Regression (with ROS, C=1.0)')
    old.append({'Dataset':r['Dataset'],'Model':m,'Reference_Source':'Stage 1 Python baseline archive (not Colab original)','Reference_Accuracy':r['Accuracy'],'Reference_Macro_F1':r['Macro_F1'],'Reference_Balanced_Accuracy':r['Balanced_Accuracy']})
comp=hold.merge(pd.DataFrame(old),on=['Dataset','Model'],how='left')
for m in ['Accuracy','Macro_F1','Balanced_Accuracy']:comp[m+'_Delta_Current_minus_Reference']=comp[m]-comp['Reference_'+m]
comp['Reference_Source']=comp['Reference_Source'].fillna('No comparable historical record')
comp.to_csv(OUT/'perbandingan_env_colab_vs_repro.csv',index=False)

# Ablation with 11 model variants in 3 feature conditions.
d='3000_data'; sp=splits[d]; allrows=[]
conditions={'All_16_features':ALL_16,'Formula_8_features':FORMULA_FEATURES,'Nonformula_8_features':NONFORMULA_FEATURES}
for cname,cols in conditions.items():
    missing=[c for c in cols if c not in sp['X_train'].columns]
    if missing:raise KeyError(f'Missing ablation features {missing}')
    xt=sp['X_train'][cols].copy(); xv=sp['X_test'][cols].copy(); yt=sp['y_train']; yv=sp['y_test']
    print('\nABLATION',cname,flush=True)
    for name,est in {**baselines(xt),**build_models(xt,yt)}.items():
        t0=time.time(); model=clone(est); model.fit(xt,yt); pr=np.asarray(model.predict(xv)).ravel(); allrows.append({'Dataset':d,'Condition':cname,'Feature_count':len(cols),'Features':' | '.join(cols),'Model':name,**mets(yv,pr),'Fit_seconds':time.time()-t0}); print(' ',name,round(allrows[-1]['Accuracy'],4),flush=True)
    pd.DataFrame(allrows).to_csv(OUT/'ablation_3000_complete_checkpoint.csv',index=False)
abl=pd.DataFrame(allrows); abl.to_csv(OUT/'ablation_3000_complete.csv',index=False)
