---
language:
- ja
- ko
- en
library_name: lightgbm
tags:
- entity-matching
- tabular-classification
- catboost
license: other
---

# 찍으면 안심 · 병원/약 매칭 모델 (v1.0.0)

LINE 챗봇 "찍으면 안심"에서 **사진에서 읽은 이름을 공식 명단의 병원·약 하나로 연결**하는 모델 두 개입니다.
사진을 읽는 일(VLM/OCR)과 카드 문장을 쓰는 일은 하지 않습니다. 글자 한 줄을 받아 후보와 판정을 돌려줍니다.

| | 병원 매칭 모델 (A, dev6) | 약 매칭 모델 (B2) |
| --- | --- | --- |
| 입력 | 광고·간판의 병원 이름 (일본어·영어·한국어) | 약 상자·약봉투의 약 이름 (한국어, 한국 약의 일본어 표기) |
| 찾는 곳 | 심평원 명단 2,640곳 (서울 피부과·성형외과 + 강남·서초·마포·중구 의원) | 식약처 허가 제품 31,083개 (주사·수액 제외) |
| 모델 | LightGBM + Isotonic 보정 | CatBoost + 확신 모델(로지스틱 회귀) + Isotonic 보정, 보험코드(9자리) 사전 |
| 확정 기준 | 맞을 확률 0.955 이상 | 0.915 이상 |

약 매칭 모델은 **한국 약을 찾는 모델**입니다. 일본 약을 한국 약으로(또는 반대로) 바꿔 주지 않습니다.

## 1. 내려받기 · 설치

```bash
pip install -U huggingface_hub
hf auth login                      # 저장소에 초대받은 계정의 읽기 토큰
hf download <조직이름>/chikumyeon-matching --local-dir chikumyeon-matching
cd chikumyeon-matching
pip install -r requirements.txt    # 버전을 바꾸면 결과가 달라질 수 있습니다
python tests/run_tests.py          # "통과"가 나오면 준비 끝
```

## 2. 쓰는 법

```python
from chikumyeon_match import match_clinic, match_drug, warmup
warmup()                                   # 서버 시작 때 한 번 (약 5초)

match_clinic("ホンデid限定特別価格 Re2O | ホンデid医院")
match_drug("베아제정")
match_drug("트라부틴정", back="트리메부틴말레산염 100mg")   # 상자 뒷면 글자가 있으면 같이
match_clinic(["オンリフ医院", "明洞ポテンツァ | ダオ医院"])   # 여러 건은 리스트로 (더 빠름)
```

라인봇(Node.js)에서 부르려면 `examples/server.py`(FastAPI)를 띄우고 `POST /clinic`, `POST /drug`로 부르면 됩니다.

### 돌려주는 값

```json
{
  "query": "ホンデid医院",
  "card": "확인",            // 확인 | 브랜드 확인 | 후보 | 되묻기
  "card_code": "confirm",    // confirm | brand_confirm | candidates | ask
  "prob": 0.9609,            // 1등이 맞을 확률 (보정된 값)
  "top1": {"name": "홍대아이디의원", "ykiho": "...", "address": "...", "departments": "...",
           "opened": "...", "foreign_patient_registered": "...", "phone": "...", "homepage": "...", "score": 0.97},
  "candidates": [ ... 최대 20개, 1등부터 ... ],
  "blocked": {"out_of_scope": false, "short_acronym": false, "branch_unclear": false},
  "branches": [ ... ]        // card가 "브랜드 확인"일 때만: 같은 이름의 모든 지점
}
```

약은 `top1`에 `name, item_seq(품목기준코드), company, ingredients, type(일반/전문), form, strength`가 들어가고, `source`가 `model` 또는 `insurance_code`(보험코드로 바로 찾음)입니다.

### 카드별로 챗봇이 할 일

| card | 뜻 | 챗봇 |
| --- | --- | --- |
| 확인 | 확률이 기준 이상이고 막는 규칙에 안 걸림 | `top1`로 안심 정보 카드 |
| 브랜드 확인 (병원만) | 체인 병원은 확실한데 지점을 모름 | `branches`로 "어느 지점인가요?" |
| 후보 | 확률 0.5 이상 | `candidates` 앞 2~3개를 버튼으로 |
| 되묻기 | 확률 0.5 미만 | "확인하지 못했어요" + 다시 찍기·직접 입력 |

확률이 높아도 **확정하지 않는 경우**(병원): 범위 밖 진료과(眼科·歯科·韓方·Hospital 등), 영문 1~2글자 이름(GU, ES), 지점 단서와 위치가 안 맞을 때.

## 3. 성능 (학습에 쓰지 않은 실제 데이터)

| | 시험지 | 첫 번째 답 정답률 | 후보 20개 안 정답 | 확정 / 오확정 |
| --- | --- | --- | --- | --- |
| 병원 | 실제 광고 192건 (강남언니 일본판·인스타그램) | 145/156 (92.9%) | 99%+ | 85 / 1 |
| 병원 (처음 보는 광고만) | v5 30건 | 25/27 (92.6%) | | 17 / 0 |
| 약 | 실제 101건 (상자 앞뒤·약봉투·일본어 표기) | 73/76 (애매 5건 제외) | 100% | 49 / 0 |

`tests/run_tests.py`가 위 숫자를 그대로 다시 냅니다. 속도는 한 건 0.1초 안팎(CPU), 처음 불러오기 약 5초입니다.

## 4. 알려진 한계

- 병원: 영문 약자를 한글 이름으로 읽는 경우(dod→디오디, ON→오앤)가 약합니다. 확정은 하지 않고 후보로 나갑니다.
- 병원: 한 장에 병원이 여러 개 나오는 광고는 이름 하나로 처리합니다(나눠서 넣어 주세요).
- 약: 한자만 있는 이름(牛黄清心元), 영문자 한 글자로 갈리는 제품(판콜에스/에이)은 후보로만 나갑니다.
- 약: 일본 현지 제품은 명단에 없으므로 "되묻기"가 정상입니다.

## 5. 개인정보

- 이 모델은 글자만 받습니다. **받은 글자를 저장하지 마세요.** 약 이름도 건강 정보입니다. 로그에는 카드·처리 시간만 남기는 것을 권합니다.
- 시험지(`tests/`)에는 약 이름·병원 이름과 정답만 있고, 사진·환자·약국 정보·SNS 계정은 없습니다.

## 6. 구성

```
chikumyeon_match/
  api.py            match_clinic, match_drug, warmup
  clinic/  drug/    전처리·후보 찾기·단서 계산 코드
  models/clinic/    lightgbm.txt, calibration.json, card.json
  models/drug/      catboost.cbm, confidence.json, calibration.json, card.json
  data/clinic/      clinic_pool.csv(심평원 명단+별칭), station_coords.csv, public_aliases.csv
  data/drug/        drug_pool.csv(식약처 허가 제품), edi_index.csv(보험코드)
tests/              run_tests.py, clinic_cases.csv, drug_cases.csv
examples/           quickstart.py, server.py
```

모델 파일은 pickle이 아니라 각 라이브러리의 안전한 형식과 JSON이라, 내려받은 파일을 열어도 코드가 실행되지 않습니다.

## 7. 데이터 출처

| 데이터 | 제공 | 기준일 |
| --- | --- | --- |
| 요양기관 개설현황 | 건강보험심사평가원 | 2025-12-31 |
| 전국 병의원·약국 현황(좌표) | 건강보험심사평가원 | 2026-09 |
| 외국인환자 유치기관 현황 | 보건복지부 | 2026-07-21 |
| 외국인 자주 찾는 병원, 의료관광 다국어 정보 | 한국보건산업진흥원·한국관광공사 | |
| 의약품 제품 허가정보(보험코드 포함) | 식품의약품안전처 | |
| 공개 병원 목록의 외국어 이름 | Creatrip·강남구청·한국관광공사 | |

각 제공기관의 이용 조건을 따릅니다. 이 저장소는 팀 내부용 비공개 저장소입니다.

## 8. 버전

- v1.0.0 (2026-11-28): 병원 dev6 + 약 B2. 온리프 영문 별칭 오류(WOOUBIT)를 명단에 반영했습니다(이 때문에 확률 값 3건이 기록과 조금 다르지만, 1등 답과 카드는 같습니다).
