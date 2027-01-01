import pandas as pd,numpy as np,matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,roc_auc_score
R="main_results/";O="figures/"
plt.rcParams.update({"font.family":"Liberation Sans","font.size":9,"axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,"axes.linewidth":.6,"xtick.major.width":.6,"ytick.major.width":.6,"axes.spines.top":False,"axes.spines.right":False,"ps.fonttype":42,"pdf.fonttype":42,"lines.linewidth":1.2})
M=["Logistic regression","Random forest","XGBoost","TabNet"]; C=dict(zip(M,["#0072B2","#B35900","#00795A","#A0437F"])); L=dict(zip(M,["-","--","-.",(0,(1,1.2))])); K=dict(zip(M,["o","s","^","D"]))
P={s:pd.read_csv(R+f"predictions_{s}.csv") for s in("internal","temporal")}; W=174/25.4
def save(f,n):
    f.savefig(O+n+".eps"); f.savefig(O+n+".png",dpi=600); plt.close(f)
def two(): 
    f,a=plt.subplots(1,2,figsize=(W,W*.47),constrained_layout=True)
    for x,l in zip(a,"ab"): x.text(-.15,1.04,l,transform=x.transAxes,fontweight="bold",fontsize=11)
    return f,a
f,ax=two()
for a,(s,x) in zip(ax,P.items()):
    for n in M:
        u,v,_=roc_curve(x.y,x[n],sample_weight=x.wt); a.plot(u,v,color=C[n],ls=L[n],label=n)
    a.plot([0,1],[0,1],color="#555",lw=.6); a.set(xlabel="1 − specificity",ylabel="Sensitivity")
ax[0].legend(frameon=False,loc="lower right",handlelength=3); save(f,"Fig1")
f,ax=two()
for a,(s,x) in zip(ax,P.items()):
    hi=0
    for n in M:
        g=pd.qcut(x[n].rank(method="first"),10,labels=False); q=[(np.average(x[n][g==i],weights=x.wt[g==i]),np.average(x.y[g==i],weights=x.wt[g==i])) for i in range(10)]
        u,v=zip(*q); hi=max(hi,*u,*v); a.plot(u,v,color=C[n],ls=L[n],marker=K[n],ms=3.2,label=n)
    a.plot([0,hi],[0,hi],color="#555",lw=.6); a.set(xlabel="Mean predicted risk",ylabel="Observed proportion")
ax[0].legend(frameon=False,loc="upper left",handlelength=3); save(f,"Fig2")
f,ax=two(); T=np.arange(.02,.41,.01)
for a,(s,x) in zip(ax,P.items()):
    w=x.wt/x.wt.sum(); nb=lambda k,t:(w*(k&(x.y==1))).sum()-(w*(k&(x.y==0))).sum()*t/(1-t)
    for n in M: a.plot(T,[nb(x[n]>=t,t) for t in T],color=C[n],ls=L[n],label=n)
    a.plot(T,[nb(np.ones(len(x),bool),t) for t in T],color="#555",lw=.8,ls=(0,(5,1,1,1,1,1)),label="Screen everyone"); a.axhline(0,color="black",lw=.8,label="Screen no one"); a.set(xlabel="Risk threshold",ylabel="Net benefit",ylim=(-.02,None))
ax[0].legend(frameon=False,loc="upper right",handlelength=3); save(f,"Fig3")
N=dict(general_health="Self-rated health",food_insecurity="Food insecurity",work_hours="Hours worked",marital="Marital status",smoking="Smoking",age="Age",employed="Employment",sleep_hours="Sleep hours",bmi="BMI",female="Sex",race="Race/ethnicity",moderate_ltpa="Moderate leisure activity",vigorous_ltpa="Vigorous leisure activity",asthma="Asthma",income_ratio="Income-to-poverty ratio",sedentary_min="Sedentary time",hypertension="Hypertension",education="Education",chd="Coronary heart disease",diabetes="Diabetes",stroke="Stroke",insured="Health insurance",heart_failure="Heart failure")
i=pd.read_csv(R+"table_importance.csv",index_col=0); i.index=[N[a] for a in i.index]; i=i.sort_values("temporal")
f,a=plt.subplots(figsize=(W*.8,5.6),constrained_layout=True); y=np.arange(len(i)); h=.38
a.barh(y+h/2,i.temporal,h,color="#B35900",edgecolor="black",lw=.4,label="2021–2023 test"); a.barh(y-h/2,i.internal,h,color="#BFE3F7",edgecolor="black",lw=.4,hatch="////",label="2013–2018 internal test")
a.set_yticks(y,i.index); a.set_ylim(-.7,len(i)-.3); a.set_xlabel("Mean absolute SHAP value (log-odds)"); a.legend(frameon=False,loc="lower right"); save(f,"Fig4")
# confirm the redrawn curves rest on the same results
L0=pd.read_csv(R+"table_performance_long.csv")
for s,x in P.items():
    for n in M:
        g=L0[(L0.set==s)&(L0.model==n)&(L0.metric=="AUROC")].estimate.item(); assert abs(roc_auc_score(x.y,x[n],sample_weight=x.wt)-g)<1e-9
print("ok")
