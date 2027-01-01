import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
OUT=Path('/mnt/data/JAIC_Tahap2_Paket')
fig,ax=plt.subplots(figsize=(16,10),dpi=300)
ax.set_xlim(0,16); ax.set_ylim(0,10); ax.axis('off')
def box(x,y,w,h,text,fontsize=10.5,lw=1.2,rounding=.12):
    p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0.04,rounding_size={rounding}',linewidth=lw,edgecolor='black',facecolor='white')
    ax.add_patch(p); ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fontsize,wrap=True,linespacing=1.23); return p
def arrow(x1,y1,x2,y2,rad=0):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,linewidth=1.2,color='black',connectionstyle=f'arc3,rad={rad}'))
ax.text(8,9.72,'Revised Research Workflow: Label Audit and Leakage-Controlled Evaluation',ha='center',va='center',fontsize=16,fontweight='bold')
box(4.25,8.75,7.5,.65,'Three datasets analyzed independently\n300 records  |  1,100 records  |  3,000 records',11.5)
arrow(8,8.74,8,8.43)
box(3.1,7.55,9.8,.83,'Dataset and target audit\nInspect target provenance, score-to-label rules, feature definitions, missing values, and potential leakage',10.5)
arrow(8,7.54,8,7.23)
box(4.15,6.35,7.7,.72,'Stratified holdout split  (80% training / 20% test)\nrandom_state = 42',11)
# Labels moved laterally away from the diagonal branch arrows.
ax.text(3.55,5.98,'TRAINING PATH',ha='center',va='center',fontsize=11,fontweight='bold')
ax.text(12.45,5.98,'HOLDOUT PATH',ha='center',va='center',fontsize=11,fontweight='bold')
arrow(6.1,6.34,4.1,5.73,rad=.05); arrow(9.9,6.34,11.9,5.73,rad=-.05)
box(.35,4.85,7.3,.78,'Training data only\nRepeatedStratifiedKFold: 5 folds × 10 repeats (50 paired split evaluations)',10.5)
box(8.35,4.85,7.3,.78,'Holdout test set\nKept at its original class distribution; never oversampled or used for tuning',10.5)
arrow(4,4.84,4,4.55); arrow(12,4.84,12,4.55)
box(.35,3.45,7.3,1.03,'Within each CV training fold only\nImputation → scaling / One-Hot Encoding → VarianceThreshold\nRandomOverSampler is applied only to the fold-training partition\nAll operations are contained in an imblearn Pipeline',9.8)
box(8.35,3.45,7.3,1.03,'Independent model assessment\nApply preprocessing learned from training data to the untouched holdout set\nReport Accuracy, Macro-F1, and Balanced Accuracy',9.8)
arrow(4,3.44,4,3.12); arrow(12,3.44,12,3.12)
box(.35,2.0,7.3,.83,'Fit baseline comparators and seven classifiers\nMajority Dummy, Logistic Regression, RF, Extra Trees, XGBoost, LightGBM,\nCatBoost, Soft Voting, and Stacking Ensemble',9.5)
box(8.35,2.0,7.3,.83,'Evaluate each trained model on holdout data\nNo class balancing is performed on holdout test observations',9.8)
# End arrows visibly above the lower reporting box; heads do not touch its border.
arrow(4,1.98,5.15,1.73,rad=-.05); arrow(12,1.98,10.85,1.73,rad=.05)
box(1.0,.62,14,.93,'Audit-oriented interpretation and reporting\nStore paired fold scores; calculate nominal confidence intervals and Friedman–Nemenyi statistics.\nUse SHAP / PFI only for eligible models; interpret results as predictive label recovery, not causal stress factors.',9.3)
ax.text(8,.27,'Class balancing occurs after the initial split and strictly inside training folds — never before data splitting.',ha='center',va='center',fontsize=10.5,fontweight='bold')
fig.subplots_adjust(left=.025,right=.975,top=.98,bottom=.04)
path=OUT/'Figure1_Pipeline_Revised.png'
fig.savefig(path,dpi=300,bbox_inches='tight',facecolor='white')
print(path)
