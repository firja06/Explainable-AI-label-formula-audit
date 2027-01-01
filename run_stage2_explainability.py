from pathlib import Path
import json, time, warnings
import numpy as np, pandas as pd
import shap, sklearn, scipy, imblearn
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, accuracy_score
warnings.filterwarnings('ignore')
SRC=Path('/mnt/data/JAIC_Tahap2_Paket/Reproducibility_Scripts/run_stage2.py')
src=SRC.read_text(encoding='utf-8')
cut=src.index("print('VERSION'")
ns={}
exec(compile(src[:cut],str(SRC),'exec'),ns)
load_prepare=ns['load_prepare']; build_models=ns['build_models']; tuned_stack=ns['tuned_stack']; FILES=ns['FILES']; SEED=ns['SEED']
OUT=Path('/mnt/data/JAIC_Tahap2_Paket'); EX=OUT/'Explainability_Stage2'; EX.mkdir(exist_ok=True)
summary=[]
for ds in ['1100_data','3000_data']:
    print('\n====',ds,'====',flush=True)
    df,X,y,le,shape,encoding=load_prepare(ds,FILES[ds])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    # Fit the tuned Stacking model using the exact Stage 1 Best_Params and Stage 2 pipeline implementation.
    model=tuned_stack(Xtr,ytr,ds)
    t0=time.time(); model.fit(Xtr,ytr); fit_s=time.time()-t0
    pred=np.asarray(model.predict(Xte)).ravel()
    print('tuned stack holdout', 'acc',accuracy_score(yte,pred),'macroF1',f1_score(yte,pred,average='macro'),'fit_s',fit_s,flush=True)
    # PFI matches original notebook protocol: macro-F1, five shuffles, seed 42, holdout data.
    t0=time.time()
    pi=permutation_importance(model,Xte,yte,scoring='f1_macro',n_repeats=5,random_state=42,n_jobs=1)
    pfi=pd.DataFrame({'Feature':Xte.columns,'Importance_Mean':pi.importances_mean,'Importance_SD':pi.importances_std}).sort_values('Importance_Mean',ascending=False).reset_index(drop=True)
    pfi.to_csv(EX/f'{ds}_permutation_importance_stage2.csv',index=False,float_format='%.12g')
    pfi_s=time.time()-t0
    # Kernel SHAP: same sampling plan as original notebook, but with currently installed SHAP version.
    bg=Xtr.sample(n=min(20,len(Xtr)),random_state=42)
    ex=Xte.sample(n=min(20,len(Xte)),random_state=42)
    cols=Xtr.columns.tolist()
    def predict_proba(values):
        v=pd.DataFrame(values,columns=cols)
        return model.predict_proba(v)
    t0=time.time()
    explainer=shap.KernelExplainer(predict_proba,bg.to_numpy(dtype=object))
    sv=explainer.shap_values(ex.to_numpy(dtype=object),nsamples=max(100,2*len(cols)+1),l1_reg=0)
    if isinstance(sv,list): arr=np.stack([np.asarray(x) for x in sv],axis=-1)
    else: arr=np.asarray(sv)
    if arr.ndim==2: means=np.mean(np.abs(arr),axis=0)
    elif arr.ndim==3:
        if arr.shape[1]==len(cols): means=np.mean(np.abs(arr),axis=(0,2))
        elif arr.shape[2]==len(cols): means=np.mean(np.abs(arr),axis=(0,1))
        else: raise RuntimeError(f'Cannot map SHAP dimensions {arr.shape} to {len(cols)} features')
    else: raise RuntimeError(f'Unexpected SHAP shape {arr.shape}')
    shap_tab=pd.DataFrame({'Feature':cols,'Mean_Absolute_SHAP':means}).sort_values('Mean_Absolute_SHAP',ascending=False).reset_index(drop=True)
    shap_tab.to_csv(EX/f'{ds}_shap_importance_stage2.csv',index=False,float_format='%.12g')
    np.save(EX/f'{ds}_shap_values_stage2.npy',arr)
    status={'Dataset':ds,'SHAP':'completed','SHAP_version':shap.__version__,'background_samples':len(bg),'explained_samples':len(ex),'features':len(cols),'nsamples':max(100,2*len(cols)+1),'shap_array_shape':str(arr.shape),'stack_fit_seconds':fit_s,'pfi_seconds':pfi_s,'shap_seconds':time.time()-t0,'holdout_accuracy':accuracy_score(yte,pred),'holdout_macro_f1':f1_score(yte,pred,average='macro')}
    summary.append(status)
    print('SHAP:',shap_tab.head(10).to_string(index=False),flush=True)
    print('PFI:',pfi.head(10).to_string(index=False),flush=True)
    print('STATUS',status,flush=True)
# Recalculate untuned CatBoost vs Stacking disagreement on the 3,000-record holdout.
ds='3000_data'
df,X,y,le,shape,encoding=load_prepare(ds,FILES[ds])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
models=build_models(Xtr,ytr)
cat=models['CatBoost']; stack=models['Stacking Ensemble']
cat.fit(Xtr,ytr); stack.fit(Xtr,ytr)
p_cat=np.asarray(cat.predict(Xte)).ravel(); p_stk=np.asarray(stack.predict(Xte)).ravel()
comp=pd.DataFrame({'Original_Row_Index':Xte.index,'Actual_Encoded':np.asarray(yte),'CatBoost_Encoded':p_cat,'Stacking_Encoded':p_stk,'Different':p_cat!=p_stk})
for col in ['Actual_Encoded','CatBoost_Encoded','Stacking_Encoded']:
    comp[col.replace('_Encoded','_Label')]=le.inverse_transform(comp[col].astype(int))
comp[comp.Different].to_csv(EX/'3000_catboost_vs_stacking_prediction_disagreements.csv',index=False)
print('\nDISAGREEMENT_COUNT',int((p_cat!=p_stk).sum()),'of',len(Xte),'holdout rows')
# Include exact number in machine-readable summary.
summary.append({'Dataset':'3000_data','CatBoost_vs_Stacking_disagreements':int((p_cat!=p_stk).sum()),'Holdout_n':len(Xte),'comparison':'untuned Stage 2 CatBoost vs untuned Stage 2 Stacking'})
pd.DataFrame(summary).to_csv(EX/'stage2_explainability_status.csv',index=False)
manifest={'Python':__import__('sys').version,'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__,'scipy':scipy.__version__,'imbalanced_learn':imblearn.__version__,'shap':shap.__version__,'seed':42,'split':'train_test_split(test_size=0.20, random_state=42, stratify=y)','SHAP':'KernelExplainer; background=20 training rows; explained=20 holdout rows; nsamples=max(100,2*n_features+1); l1_reg=0','PFI':'permutation_importance; scoring=f1_macro; n_repeats=5; random_state=42; holdout subset','model':'Tuned Stacking (RF, XGBoost, CatBoost tuned with Stage 1 Best_Params; LogisticRegression meta learner)','dataset_300':'not re-run for interpretation because it did not reliably outperform majority baseline; Tahap 1 SHAP/PFI kept only in archival folder and excluded from interpretation'}
(EX/'environment_and_protocol.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
print('EXPLAINABILITY DONE')
