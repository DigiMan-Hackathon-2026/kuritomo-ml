"""라인봇(Node.js)이 부를 수 있는 작은 HTTP 서버 예시.

    pip install fastapi uvicorn
    uvicorn examples.server:app --port 8001

POST /clinic  {"text": "ホンデid医院", "area_hint": ""}
POST /drug    {"front": "베아제정", "back": null}
※ 받은 글자는 저장하지 마세요(약 이름도 건강 정보입니다). 로그에는 판정 카드와 처리 시간만 남기는 것을 권합니다.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi import FastAPI
from pydantic import BaseModel
from chikumyeon_match import match_clinic, match_drug, warmup

app = FastAPI()
warmup()


class ClinicIn(BaseModel):
    text: str
    area_hint: str = ''
    top_k: int = 20


class DrugIn(BaseModel):
    front: str
    back: str | None = None
    top_k: int = 20


@app.post('/clinic')
def clinic(x: ClinicIn):
    return match_clinic(x.text, x.area_hint, x.top_k)


@app.post('/drug')
def drug(x: DrugIn):
    return match_drug(x.front, x.back, x.top_k)
