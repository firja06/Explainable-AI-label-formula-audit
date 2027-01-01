from pathlib import Path
import warnings,time,json
import numpy as np,pandas as pd,shap
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')
SRC=Path('/mnt/data/JAIC_Tahap2_Paket/Reproducibility_Scripts/run_stage2.py'); src=SRC.read_text(); ns={}; exec(compile(src[:src.index("print('VERSION'")],str(SRC),'exec'),ns)
df,X,y,le,shape,encoding=ns['load_prepare']('3000_data',ns['FILES']['3000_data'])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
model=ns['tuned_stack'](Xtr,ytr,'3000_data'); model.fit(Xtr,ytr)
bg=Xtr.sample(n=min(15,len(Xtr)),random_state=42); ex=Xte.sample(n=min(10,len(Xte)),random_state=42); cols=Xtr.columns.tolist()
def predict_proba(values): return model.predict_proba(pd.DataFrame(values,columns=cols))
print('RUN KERNEL SHAP', 'shap',shap.__version__,'background',len(bg),'explain',len(ex),'nsamples',50,flush=True)
t0=time.time(); exp=shap.KernelExplainer(predict_proba,bg.to_numpy(dtype=object)); vals=exp.shap_values(ex.to_numpy(dtype=object),nsamples=50,l1_reg=0)
if isinstance(vals,list): arr=np.stack([np.asarray(x) for x in vals],axis=-1)
else: arr=np.asarray(vals)
if arr.ndim==2: mean=np.mean(np.abs(arr),axis=0)
elif arr.ndim==3:
 if arr.shape[1]==len(cols): mean=np.mean(np.abs(arr),axis=(0,2))
 elif arr.shape[2]==len(cols): mean=np.mean(np.abs(arr),axis=(0,1))
 else: raise RuntimeError(arr.shape)
else: raise RuntimeError(arr.shape)
tab=pd.DataFrame({'Feature':cols,'Mean_Absolute_SHAP':mean}).sort_values('Mean_Absolute_SHAP',ascending=False).reset_index(drop=True)
out=Path('/mnt/data/JAIC_Tahap2_Paket/Explainability_Stage2'); tab.to_csv(out/'3000_data_shap_tuned_stacking_stage2.csv',index=False,float_format='%.12g'); np.save(out/'3000_data_shap_values_tuned_stacking_stage2.npy',arr)
meta={'Dataset':'3000_data','Model':'Tuned Stacking (RF, XGBoost, CatBoost tuned; LR meta learner)','Method':'Kernel SHAP on raw mixed features','SHAP_Version':shap.__version__,'Background_Samples':len(bg),'Explained_Samples':len(ex),'NSamples':50,'L1_Regularization':0,'SHAP_Array_Shape':str(arr.shape),'Runtime_Seconds':time.time()-t0,'Note':'Reduced sample budget compared with original Colab config (20 background, 20 explained, 100 nsamples) due high runtime in this environment; interpret as exploratory.'}
(out/'3000_data_shap_tuned_stacking_stage2_status.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
print(tab.to_string(index=False)); print(meta)
