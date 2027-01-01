from pathlib import Path
import warnings,json,time
import numpy as np,pandas as pd,shap
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score,f1_score
warnings.filterwarnings('ignore')
SRC=Path('/mnt/data/JAIC_Tahap2_Paket/Reproducibility_Scripts/run_stage2.py'); src=SRC.read_text(); ns={}; exec(compile(src[:src.index("print('VERSION'")],str(SRC),'exec'),ns)
load=ns['load_prepare']; build=ns['build_models']; baseline=ns['baselines']; FILES=ns['FILES']
OUT=Path('/mnt/data/JAIC_Tahap2_Paket/Explainability_Stage2'); OUT.mkdir(exist_ok=True)
ds='3000_data'; df,X,y,le,shape,enc=load(ds,FILES[ds]); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
# Highest performing audited baseline: Logistic Regression, no ROS, C=100.
lin=baseline(Xtr)['Logistic Regression (no ROS, C=100.0)']; lin.fit(Xtr,ytr); pred=lin.predict(Xte)
print('LR C100 holdout',accuracy_score(yte,pred),f1_score(yte,pred,average='macro'))
# SHAP on transformed feature space with a linear explainer; aggregate encoded columns back to original raw features.
prep=lin.named_steps['preprocess']; vt=lin.named_steps['remove_constant']; clf=lin.named_steps['clf']
Xt=vt.transform(prep.transform(Xtr)); Xe=vt.transform(prep.transform(Xte))
fn0=np.asarray(prep.get_feature_names_out()); fn=fn0[vt.get_support()]
rng=np.random.RandomState(42); bg_idx=rng.choice(len(Xt),size=min(20,len(Xt)),replace=False); ex_idx=rng.choice(len(Xe),size=min(20,len(Xe)),replace=False)
bg=np.asarray(Xt)[bg_idx]; ex=np.asarray(Xe)[ex_idx]
explainer=shap.LinearExplainer(clf,bg)
sv=explainer.shap_values(ex)
if isinstance(sv,list): arr=np.stack([np.asarray(a) for a in sv],axis=-1)
else: arr=np.asarray(sv)
if arr.ndim==2: mabs=np.mean(np.abs(arr),axis=0)
elif arr.ndim==3:
 if arr.shape[1]==len(fn): mabs=np.mean(np.abs(arr),axis=(0,2))
 elif arr.shape[2]==len(fn): mabs=np.mean(np.abs(arr),axis=(0,1))
 else: raise RuntimeError((arr.shape,len(fn)))
else: raise RuntimeError(arr.shape)
# aggregate encoded one-hot columns back to raw field names
mapping=[]
for name in fn:
 s=str(name)
 # ColumnTransformer emits raw numeric name or e.g. Physical_Exercise_No
 base=s
 if s not in X.columns:
  matches=[col for col in X.columns if s.startswith(str(col)+'_')]
  if matches: base=max(matches,key=len)
 mapping.append(base)
sh=pd.DataFrame({'Encoded_Feature':fn,'Original_Feature':mapping,'Mean_Absolute_SHAP':mabs})
shagg=sh.groupby('Original_Feature',as_index=False).Mean_Absolute_SHAP.sum().sort_values('Mean_Absolute_SHAP',ascending=False).reset_index(drop=True)
sh.to_csv(OUT/'3000_data_shap_linear_lr_c100_encoded_stage2.csv',index=False,float_format='%.12g')
shagg.rename(columns={'Original_Feature':'Feature'}).to_csv(OUT/'3000_data_shap_linear_lr_c100_stage2.csv',index=False,float_format='%.12g')
# PFI on the same strongest linear baseline.
pi=permutation_importance(lin,Xte,yte,scoring='f1_macro',n_repeats=5,random_state=42,n_jobs=1)
pfi=pd.DataFrame({'Feature':Xte.columns,'Importance_Mean':pi.importances_mean,'Importance_SD':pi.importances_std}).sort_values('Importance_Mean',ascending=False).reset_index(drop=True)
pfi.to_csv(OUT/'3000_data_permutation_importance_lr_c100_stage2.csv',index=False,float_format='%.12g')
# Recompute the requested count for the two untuned Stage 2 classifiers on the exact holdout split.
models=build(Xtr,ytr); cat=models['CatBoost']; stk=models['Stacking Ensemble']
t0=time.time(); cat.fit(Xtr,ytr); stk.fit(Xtr,ytr)
p_cat=np.asarray(cat.predict(Xte)).ravel(); p_stk=np.asarray(stk.predict(Xte)).ravel()
comp=pd.DataFrame({'Original_Row_Index':Xte.index,'Actual_Encoded':np.asarray(yte),'CatBoost_Encoded':p_cat,'Stacking_Encoded':p_stk,'Different':p_cat!=p_stk})
for c in ['Actual_Encoded','CatBoost_Encoded','Stacking_Encoded']:
 comp[c.replace('_Encoded','_Label')]=le.inverse_transform(comp[c].astype(int))
comp[comp.Different].to_csv(OUT/'3000_catboost_vs_stacking_prediction_disagreements.csv',index=False)
summary={'Dataset':'3000_data','SHAP_Model':'Logistic Regression (no ROS, C=100.0)','SHAP_Method':'shap.LinearExplainer on preprocessed train matrix; 20 background and 20 holdout rows; encoded columns summed to original fields','SHAP_Version':shap.__version__,'Holdout_Accuracy':accuracy_score(yte,pred),'Holdout_Macro_F1':f1_score(yte,pred,average='macro'),'PFI_Model':'Logistic Regression (no ROS, C=100.0)','PFI_Metric':'macro-F1','PFI_Repeats':5,'CatBoost_vs_Stacking_Untuned_Disagreements':int((p_cat!=p_stk).sum()),'Holdout_N':len(Xte),'CatBoost_Stacking_fit_seconds':time.time()-t0}
(OUT/'3000_data_linear_explainability_status.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
print('SHAP RANKS\n',shagg.head(16).to_string(index=False)); print('PFI RANKS\n',pfi.head(16).to_string(index=False)); print('DISAGREE',summary['CatBoost_vs_Stacking_Untuned_Disagreements']);print('SAVED',summary)
