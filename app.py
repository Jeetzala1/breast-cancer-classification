from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any
from predict import predict
app=FastAPI(title='Breast Cancer Classification (Educational)')
class Request(BaseModel):
    features:list[Any]
@app.post('/predict')
def inference(request:Request):
    try: return predict(request.features)
    except ValueError as e: raise HTTPException(status_code=422,detail=str(e))
