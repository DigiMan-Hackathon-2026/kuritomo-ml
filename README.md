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

# 찍으면 안심 · 병원/약 매칭 모델 (v1.2.1)

LINE 챗봇 "찍으면 안심"에서 **사진에서 읽은 이름을 공식 명단의 병원·약 하나로 연결**하는 모델 두 개입니다.
사진을 읽는 일(VLM/OCR)과 카드 문장을 쓰는 일은 하지 않습니다. 글자 한 줄을 받아 후보와 판정을 돌려줍니다.

| | 병원 매칭 모델 (A, v1.1) | 약 매칭 모델 (B2) |
| --- | --- | --- |
| 입력 | 광고·간판의 병원 이름 (일본어·영어·한국어) | 약 상자·약봉투의 약 이름 (한국어, 한국 약의 일본어 표기) |
| 찾는 곳 | 심평원 명단 2,640곳 (서울 피부과·성형외과 + 강남·서초·마포·중구 의원) | 식약처 허가 제품 31,083개 (주사·수액 제외) |
| 모델 | LightGBM + Isotonic 보정 | CatBoost + 확신 모델(로지스틱 회귀) + Isotonic 보정, 보험코드(9자리) 사전 |
| 확정 기준 | 맞을 확률 0.93 이상 | 0.915 이상 |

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
from chikumyeon_match import drug_info, similar_korean_drugs, compare_ingredients, match_ingredients_ja
warmup()                                   # 서버 시작 때 한 번 (약 5초)

match_clinic("ホンデid限定特別価格 Re2O | ホンデid医院")
match_drug("베아제정")
match_drug("트라부틴정", back="트리메부틴말레산염 100mg")   # 상자 뒷면 글자가 있으면 같이
match_clinic(["オンリフ医院", "明洞ポテンツァ | ダオ医院"])   # 여러 건은 리스트로 (더 빠름)

# v1.2: 약 정보·성분 비교
r = match_drug("타이레놀정500밀리그람"); r["info"]       # 1등 약의 효능·주의·일본어 고정 문구
drug_info("202106092")                                   # 품목기준코드로 바로
similar_korean_drugs(["イブプロフェン", "無水カフェイン"])  # 흐름 B: 일본 약 성분과 겹치는 한국 일반약 2~3개
compare_ingredients("202106092", ["アセトアミノフェン"])    # 흐름 A: 받은 한국 약 vs 일본 약 성분표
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

### 약 정보 (`info`, `drug_info`) — v1.2

| 칸 | 내용 |
| --- | --- |
| `efficacy` | 효능. 일반약은 e약은요 쉬운 설명, 전문약은 허가 효능효과를 카드용으로 줄인 것 (모든 약 100%) |
| `usage`, `cautions_ko`, `interactions_ko`, `side_effects_ko`, `storage_ko` | 일반약 중 e약은요가 있는 약(4,723개)만. 한국어 원문 |
| `notes_ja` | 원문에 있는 주의 유형별 **일본어 고정 문구** 최대 4개 (나이 제한·졸음·음주·임부·수유·다른 약·간신장·장기 사용). 번역하지 않음 |
| `note_ja_last` | 공통 문구. 전문약은 「処方薬です。注意事項は薬剤師さんの服薬説明に従ってください。」 |
| `source`, `source_date` | 카드 하단 출처·기준일 |

나이 제한 문구는 원문에 "12세 미만의 소아는 이 약을 복용하지 마십시오"처럼 분명히 있을 때만, 숫자도 원문 그대로 붙습니다.

### 일본 성분 연결 (`match_ingredients_ja`, `similar_korean_drugs`, `compare_ingredients`) — v1.2

일본 약 상자 성분표의 성분 이름(가타카나·한자)을 한국 허가 성분(영문)에 연결합니다. 염·수화물 꼬리말(塩酸塩, 水和物…)은 떼고 본체끼리 비교합니다.
일본 일반약 성분 50개 시험에서 50개 모두 맞게 연결(`tests/ingredient_cases.py`). 생약(한자 엑스 등)은 억지로 잇지 않고 `base: None`(확인 못 한 성분)으로 돌려줍니다.
`similar_korean_drugs`는 같은 성분 조합 → 많이 겹침 → 일반약 → 정보 있는 약 순으로, 브랜드당 하나씩 돌려줍니다. 결과는 "성분이 겹치는 제품"이지 "같은 약"이 아니므로, 카드에 반드시 "구매 전 약사에게 확인"을 붙여 주세요.

### 카드별로 챗봇이 할 일

| card | 뜻 | 챗봇 |
| --- | --- | --- |
| 확인 | 확률이 기준 이상이고 막는 규칙에 안 걸림 | `top1`로 안심 정보 카드 |
| 브랜드 확인 (병원만) | 체인 병원은 확실한데 지점을 모름 | `branches`로 "어느 지점인가요?" |
| 후보 | 확률 0.5 이상 | `candidates` 앞 2~3개를 버튼으로 |
| 되묻기 | 확률 0.5 미만 | 다시 찍기·직접 입력. **`maybe`가 비어 있지 않으면(확률 0.3 이상)** 「もしかして」(혹시 이곳인가요?) 후보 3개를 버튼으로 함께 + "여기에 없어요" 버튼 |

확률이 높아도 **확정하지 않는 경우**(병원): 범위 밖 진료과(眼科·歯科·韓方·Hospital 등), 영문 1~2글자 이름(GU, ES), 지점 단서와 위치가 안 맞을 때.

## 3. 성능 (학습에 쓰지 않은 실제 데이터)

| | 시험지 | 첫 번째 답 정답률 | 후보 20개 안 정답 | 확정 / 오확정 |
| --- | --- | --- | --- | --- |
| 병원 | 실제 광고 192건 (강남언니 일본판·인스타그램) | 150/156 (96.2%) | 99%+ | 88 / 2 |
| 병원 (처음 보는 광고만) | v5 30건 | 27/27 (100%) | | 15 / 0 |
| 약 | 실제 101건 (상자 앞뒤·약봉투·일본어 표기) | 73/76 (애매 5건 제외) | 100% | 49 / 0 |

`tests/run_tests.py`가 위 숫자를 그대로 다시 냅니다. 속도는 한 건 0.1초 안팎(CPU), 처음 불러오기 약 5초입니다.

## 4. 알려진 한계

- 병원: 일본어로 소리가 똑같은 이름(클림·크림 → 둘 다 クリム)은 글자만으로 구분할 수 없습니다. 현재 오확정 2건 중 1건이 이 경우입니다.
- 병원: 병원이 이름을 바꿨거나(밴스 → 밴스모자이너) 뜻으로 지은 이름(ダブルM → 민앤민)은 별명으로 등록해야 찾습니다.
- 병원: 실제 광고 시험지(v4·v5)는 개발 중 여러 번 확인한 데이터라, 위 숫자는 처음 보는 광고보다 조금 좋게 나왔을 수 있습니다.
- 병원: 한 장에 병원이 여러 개 나오는 광고는 이름 하나로 처리합니다(나눠서 넣어 주세요).
- 약: 한자만 있는 이름(牛黄清心元), 영문자 한 글자로 갈리는 제품(판콜에스/에이)은 후보로만 나갑니다.
- 약: 일본 현지 제품은 명단에 없으므로 "되묻기"가 정상입니다. 일본 약은 성분표를 읽어 `similar_korean_drugs`로 처리하세요.
- 약 정보: 일본어 고정 문구 8종은 **원어민 검수 전 초안**입니다. 전문약 효능은 한국어(의학 용어 포함)만 있습니다.
- 성분 연결: 시험 50개는 자주 나오는 성분 위주입니다. 드문 성분·생약은 연결이 안 되거나 틀릴 수 있어 `score`가 낮으면 사람 확인을 권합니다.

## 5. 개인정보

- 이 모델은 글자만 받습니다. **받은 글자를 저장하지 마세요.** 약 이름도 건강 정보입니다. 로그에는 카드·처리 시간만 남기는 것을 권합니다.
- 시험지(`tests/`)에는 약 이름·병원 이름과 정답만 있고, 사진·환자·약국 정보·SNS 계정은 없습니다.

## 6. 구성

```
chikumyeon_match/
  api.py            match_clinic, match_drug, warmup, drug_info, match_ingredients_ja, similar_korean_drugs, compare_ingredients
  clinic/  drug/    전처리·후보 찾기·단서 계산 코드
  models/clinic/    lightgbm.txt, calibration.json, card.json
  models/drug/      catboost.cbm, confidence.json, calibration.json, card.json
  data/clinic/      clinic_pool.csv(심평원 명단+별칭), station_coords.csv, public_aliases.csv
  data/drug/        drug_pool.csv(식약처 허가 제품), edi_index.csv(보험코드), easy_info.csv(e약은요), rx_efficacy.csv(허가 효능효과)
tests/              run_tests.py, clinic_cases.csv, drug_cases.csv, ingredient_cases.py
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
| 의약품 제품 허가정보(보험코드 포함) | 식품의약품안전처 | 2026-11-26 받음 |
| 의약품개요정보(e약은요) | 식품의약품안전처 | 2026-11-26 받음 |
| 의약품 제품 허가 상세정보(효능효과) | 식품의약품안전처 | 2026-11-28 받음 |
| 공개 병원 목록의 외국어 이름 | Creatrip·강남구청·한국관광공사 | |

각 제공기관의 이용 조건을 따릅니다. 이 저장소는 팀 내부용 비공개 저장소입니다.

## 8. 버전

- v1.2.1 (2026-11-28): ① 병원 이름 속 일반 영어 낱말(PLASTIC·SURGERY·DERMATOLOGY·SKIN·BEAUTY·CLINIC 등)을 가타카나·알파벳으로 덧붙이지 않도록 수정 — v1.2.0에서 "PLADEN PLASTIC SURGERY"가 확인(1.00)→되묻기(0.37)로 떨어진 문제 해결(다시 확인 1.00). 시험지 결과는 같거나 1건 나아짐(150/156 유지). ② 되묻기라도 확률 0.3 이상이면 결과에 `maybe`(후보 3개)를 넣음 — 시험지의 되묻기 31건 중 27건은 1등이 정답이었음.
- v1.2.0 (2026-11-28): 약 정보·성분 비교 추가. `match_drug` 결과에 `info`(효능·주의·일본어 고정 문구, 모든 약 100%), 새 함수 `drug_info`, `match_ingredients_ja`, `similar_korean_drugs`, `compare_ingredients`. 매칭 결과(병원·약)는 v1.1과 같습니다.
- v1.1.0 (2026-11-28): 병원 모델 업데이트. 명단 이름을 알파벳 이름으로 읽어 영문 약자 별칭 158곳 추가(디오디→DOD, 오앤→ON, 청담오케이→청담OK), 약자 합성 문제로 재학습. 광고 쪽 영어 낱말을 가타카나 소리로 읽기(AND→アンド, The wellness→ザウェルネス), 사전에 없는 소문자 약자(dod) 읽기. 정답 145→150/156, 처음 보는 광고 25→27/27. 확정 기준이 0.955 → 0.93으로 바뀜(보정 데이터 기준 자동 계산). 오확정 1→2건(クリム 동음 이름, 약자와 무관). 피처 29개·VLM 입력 형식은 그대로입니다. 약 모델은 변경 없음.
- v1.0.0 (2026-11-28): 병원 dev6 + 약 B2. 온리프 영문 별칭 오류(WOOUBIT)를 명단에 반영했습니다(이 때문에 확률 값 3건이 기록과 조금 다르지만, 1등 답과 카드는 같습니다).
