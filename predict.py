import argparse,json,math
from pathlib import Path
import joblib
import pandas as pd
ROOT=Path(__file__).resolve().parent
def predict(values):
    if not isinstance(values,list) or len(values)!=30: raise ValueError('Exactly 30 ordered values required')
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in values): raise ValueError('All values must be finite numbers; missing values are not allowed')
    model=joblib.load(ROOT/'model.joblib')
    X=pd.DataFrame([values],columns=json.loads((ROOT/'feature_order.json').read_text()))
    label=int(model.predict(X)[0]); probs=model.predict_proba(X)[0]
    return {'label':label,'class':'malignant' if label==0 else 'benign','probabilities':{('malignant' if c==0 else 'benign'):float(p) for c,p in zip(model.classes_,probs)}}
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('input',help='JSON file containing an array of 30 numbers'); args=parser.parse_args()
    try: print(json.dumps(predict(json.loads(Path(args.input).read_text())),indent=2))
    except (ValueError,OSError) as e: parser.exit(2,f'Error: {e}\n')
