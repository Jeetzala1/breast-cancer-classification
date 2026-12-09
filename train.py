import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, make_scorer
ROOT=Path(__file__).resolve().parent
FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
def main():
    data=load_breast_cancer(as_frame=True)
    df=data.frame
    print(df.head(10).to_string()); print('Dimensions:',df.shape); print(df.describe().to_string()); print('Labels:',data.target_names); print('Missing:',df.isna().sum().to_string()); print('Duplicates:',df.duplicated().sum())
    df=df.drop_duplicates()
    X=df.drop(columns='target'); y=df.target
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    # Exploratory feature relationships use training data only.
    corr=Xtr.assign(target=ytr).corr()
    top=corr.target.drop('target').abs().nlargest(5)
    print('Top training correlations:',top)
    fig,ax=plt.subplots(); ytr.value_counts().sort_index().plot.bar(ax=ax); ax.set_xticklabels(['Malignant (0)','Benign (1)'],rotation=0); ax.set_ylabel('Training samples'); fig.tight_layout(); fig.savefig(FIG/'class_distribution.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,11)); im=ax.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1); ax.set_xticks(range(len(corr)),corr.columns,rotation=90,fontsize=7); ax.set_yticks(range(len(corr)),corr.columns,fontsize=7); fig.colorbar(im); fig.tight_layout(); fig.savefig(FIG/'correlation_heatmap.png'); plt.close(fig)
    models={'Dummy':Pipeline([('model',DummyClassifier(strategy='most_frequent'))]),'Logistic Regression':Pipeline([('scale',StandardScaler()),('model',LogisticRegression(max_iter=3000,random_state=42))]),'Random Forest':Pipeline([('model',RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=-1))])}
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    scoring={'accuracy':'accuracy','malignant_recall':make_scorer(recall_score,pos_label=0),'malignant_precision':make_scorer(precision_score,pos_label=0,zero_division=0),'malignant_f1':make_scorer(f1_score,pos_label=0,zero_division=0)}
    results={}
    for name,model in models.items():
        scores=cross_validate(model,Xtr,ytr,cv=cv,scoring=scoring)
        results[name]={k:float(scores['test_'+k].mean()) for k in scoring}
    best=max(results,key=lambda n:(results[n]['malignant_recall'],results[n]['malignant_precision']))
    model=models[best].fit(Xtr,ytr); pred=model.predict(Xte); cm=confusion_matrix(yte,pred,labels=[0,1])
    test={'accuracy':accuracy_score(yte,pred),'precision_malignant':precision_score(yte,pred,pos_label=0,zero_division=0),'recall_malignant':recall_score(yte,pred,pos_label=0),'f1_malignant':f1_score(yte,pred,pos_label=0),'missed_malignant':int(cm[0,1]),'benign_false_alarms':int(cm[1,0]),'confusion_matrix':cm.tolist()}
    fig,ax=plt.subplots(); ConfusionMatrixDisplay(cm,display_labels=['Malignant (0)','Benign (1)']).plot(ax=ax); fig.tight_layout(); fig.savefig(FIG/'confusion_matrix.png'); plt.close(fig)
    fig,ax=plt.subplots(); pd.DataFrame(results).T.plot.bar(ax=ax); ax.set_ylim(0,1.1); ax.tick_params(axis='x',rotation=15); fig.tight_layout(); fig.savefig(FIG/'model_comparison.png'); plt.close(fig)
    joblib.dump(model,ROOT/'model.joblib'); (ROOT/'example_input.json').write_text(json.dumps(Xtr.iloc[0].tolist())); (ROOT/'feature_order.json').write_text(json.dumps(list(X.columns),indent=2)); metrics={'cv':results,'selected':best,'test':test,'train_size':len(Xtr),'test_size':len(Xte),'training_class_counts':ytr.value_counts().to_dict(),'top_features':top.to_dict(),'missing':int(data.frame.isna().sum().sum()),'duplicates':int(data.frame.duplicated().sum())}; (ROOT/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
