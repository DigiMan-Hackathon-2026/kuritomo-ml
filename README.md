<div align="center">

# クリとも ML · 병원/약 매칭 모델

**사진에서 읽은 이름 한 줄을 공식 명단의 병원·약 하나로 연결하는 엔티티 매칭 모델**

クリとも(찍으면 안심) 서비스의 Layer 2 · 인식 및 엔티티 매칭 모듈

[![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-chikumyeon--matching-FFD21E?style=flat-square)](https://huggingface.co/chikumyeon-team/chikumyeon-matching)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white&style=flat-square)
![LightGBM](https://img.shields.io/badge/LightGBM-병원_매칭-EB5E28?style=flat-square)
![CatBoost](https://img.shields.io/badge/CatBoost-약_매칭-FFCC00?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white&style=flat-square)
![version](https://img.shields.io/badge/version-v1.2.2-blue?style=flat-square)
![license](https://img.shields.io/badge/code-MIT-green?style=flat-square)

[팀 소개](https://github.com/DigiMan-Hackathon-2026) · [Hugging Face 모델](https://huggingface.co/chikumyeon-team/chikumyeon-matching) · [모델 카드 원문](MODEL_CARD.md) · [최종 보고서](https://github.com/DigiMan-Hackathon-2026/docs/blob/main/韓国語/기획안/Doc2.6_Model_Final_Report.pdf)

</div>

---

## 한눈에 보기

| | 병원 매칭 (A, v1.1) | 약 매칭 (B2) |
| --- | --- | --- |
| **입력** | 광고·간판의 병원 이름 (일본어·영어·한국어) | 약 상자·약봉투의 약 이름 (한국어, 일본어 표기) |
| **찾는 곳** | 심평원 명단 **2,640곳** (서울 피부과·성형외과 + 강남·서초·마포·중구 의원) | 식약처 허가 제품 **31,083개** (주사·수액 제외) |
| **모델** | LightGBM + Isotonic 보정 | CatBoost + 확신 모델(로지스틱 회귀) + Isotonic 보정, 보험코드 사전 |
| **확정 기준** | 맞을 확률 0.93 이상 | 0.915 이상 |
| **첫 번째 답 정답률** | **91.7%** (143/156, 실제 광고) | **96.1%** (73/76, 실제 약 사진 글자) |
| **후보 20개 안 정답** | 99% 이상 | 100% |
| **오확정** | 2건 / 확정 84건 | **0건** / 확정 49건 |
| **속도** | 한 건 약 0.1초 (CPU) | 한 건 약 0.1초 (CPU) |

> 사진을 읽는 일(VLM/OCR)과 안내 카드 문장을 쓰는 일은 하지 않습니다. **글자 한 줄을 받아 후보와 판정을 돌려주는 일**만 합니다.

---

## 전체 설계도

クリとも는 세 레이어로 나뉩니다. 이 저장소는 가운데 **Layer 2**입니다.

```mermaid
flowchart LR
    U["📱 일본인 여행객<br/>LINE 채팅방"] -->|광고 캡처·약 사진| L1

    subgraph L1["Layer 1 · line-agent"]
        W["Webhook"] --> OCR["VLM / OCR<br/>사진 → 글자"]
    end

    OCR -->|"이름 텍스트 한 줄"| L2

    subgraph L2["Layer 2 · kuritomo-ml ⭐ (이 저장소)"]
        MC["match_clinic()<br/>LightGBM"]
        MD["match_drug()<br/>CatBoost"]
    end

    MC -->|"top1 · 후보 · 판정"| K["Layer 3 · kurinikku<br/>클리닉 안심 카드"]
    MD -->|"top1 · 후보 · 판정 · info"| S["Layer 3 · kusuri<br/>의약품 안내 카드"]

    K --> R["🇯🇵 일본어 결과 카드"]
    S --> R
    R --> U
```

- Layer 3 모듈은 이 모델의 버전을 고정해서 쓰기 때문에 언제 돌려도 같은 결과가 나옵니다.
- 라인봇(Node.js)에서는 `examples/server.py`(FastAPI)를 띄워 `POST /clinic`, `POST /drug`로 부릅니다.

---

## 병원 매칭 파이프라인

광고에는 일본어·영어 이름만 있고 공식 명단에는 한국어 이름만 있습니다. 그 사이를 표기 변환과 별칭으로 이어 줍니다.

```mermaid
flowchart TD
    A["입력: 광고 속 병원 이름<br/>예) ホンデid限定特別価格 | ホンデid医院"] --> B["전처리<br/>광고 문구·일반 영어 낱말 정리"]
    B --> C["표기 변환<br/>가나 ↔ 로마자 · 외래어 가나 읽기 · 영문 약자 읽기"]
    C --> D["후보 찾기<br/>심평원 명단 2,640곳 + 공공 별칭<br/>→ 후보 최대 20개"]
    D --> E["단서 계산 (피처 29개)<br/>이름·발음 비교 · 지점 단서 등"]
    E --> F["LightGBM 순위 모델"]
    F --> G["Isotonic 보정<br/>→ 1등이 맞을 확률"]
    G --> H{"막는 규칙<br/>범위 밖 진료과 · 영문 1~2글자 · 지점 불일치"}
    H --> I["판정 카드"]
```

## 약 매칭 파이프라인

약은 상자 앞뒤 글자를 함께 쓰고, 보험코드가 보이면 모델을 거치지 않고 바로 찾습니다.

```mermaid
flowchart TD
    A["입력: 약 이름 (+ 상자 뒷면 글자)<br/>예) 트라부틴정 / 트리메부틴말레산염 100mg"] --> B{"보험코드<br/>9자리가 있나?"}
    B -->|있음| C["보험코드 사전에서 바로 찾기<br/>source = insurance_code"]
    B -->|없음| D["이름 정규화 · 일본어 표기 변환"]
    D --> E["후보 찾기<br/>식약처 허가 제품 31,083개"]
    E --> F["CatBoost 순위 모델"]
    F --> G["확신 모델 (로지스틱 회귀)<br/>+ Isotonic 보정"]
    C --> H["판정 카드"]
    G --> H
    H --> I["info 붙이기<br/>효능 · 주의 · 일본어 고정 문구 · 출처/기준일"]
```

---

## 판정 4단계

의료 정보는 틀리면 위험하기 때문에, **확률이 낮으면 추측하지 않고 되묻는 것**이 설계 원칙입니다.

```mermaid
flowchart TD
    P["보정된 확률 p<br/>(1등이 맞을 확률)"] --> Q{"p ≥ 확정 기준<br/>(병원 0.93 · 약 0.915)<br/>+ 막는 규칙 통과?"}
    Q -->|예| R{"체인 병원인데<br/>지점을 모름?"}
    R -->|아니오| C1["✅ 확인<br/>top1으로 안심 카드"]
    R -->|예| C2["🏥 브랜드 확인<br/>'어느 지점인가요?'"]
    Q -->|아니오| S{"p ≥ 0.5?"}
    S -->|예| C3["🔘 후보<br/>앞 2~3개를 버튼으로"]
    S -->|아니오| C4["❓ 되묻기<br/>재촬영·직접 입력<br/>p ≥ 0.3이면 「もしかして」 후보 3개"]
```

| card | card_code | 뜻 | 챗봇이 할 일 |
| --- | --- | --- | --- |
| 확인 | `confirm` | 확률이 기준 이상이고 막는 규칙에 안 걸림 | `top1`로 안심 정보 카드 |
| 브랜드 확인 | `brand_confirm` | 체인 병원은 확실한데 지점을 모름 (병원만) | `branches`로 지점 묻기 |
| 후보 | `candidates` | 확률 0.5 이상 | `candidates` 앞 2~3개를 버튼으로 |
| 되묻기 | `ask` | 확률 0.5 미만 | 다시 찍기·직접 입력, `maybe` 후보 함께 |

---

## 빠른 시작

```bash
pip install -U huggingface_hub
hf download chikumyeon-team/chikumyeon-matching --local-dir chikumyeon-matching
cd chikumyeon-matching
pip install -r requirements.txt    # 버전을 바꾸면 결과가 달라질 수 있습니다
python tests/run_tests.py          # "통과"가 나오면 준비 끝
```

```python
from chikumyeon_match import match_clinic, match_drug, warmup
from chikumyeon_match import drug_info, similar_korean_drugs, compare_ingredients

warmup()                                              # 서버 시작 때 한 번 (약 5초)

match_clinic("ホンデid限定特別価格 Re2O | ホンデid医院")
match_drug("트라부틴정", back="트리메부틴말레산염 100mg")  # 상자 뒷면 글자가 있으면 같이
match_clinic(["オンリフ医院", "明洞ポテンツァ | ダオ医院"])  # 여러 건은 리스트로 (더 빠름)

match_drug("타이레놀정500밀리그람")["info"]             # 효능·주의·일본어 고정 문구
similar_korean_drugs(["イブプロフェン", "無水カフェイン"])  # 일본 약 성분과 겹치는 한국 일반약
compare_ingredients("202106092", ["アセトアミノフェン"])   # 한국 약 vs 일본 약 성분표
```

<details>
<summary><b>돌려주는 값 예시</b></summary>

```json
{
  "query": "ホンデid医院",
  "card": "확인",
  "card_code": "confirm",
  "prob": 0.9609,
  "top1": {"name": "홍대아이디의원", "ykiho": "...", "address": "...", "departments": "...",
           "opened": "...", "foreign_patient_registered": "...", "score": 0.97},
  "candidates": ["... 최대 20개, 1등부터 ..."],
  "blocked": {"out_of_scope": false, "short_acronym": false, "branch_unclear": false}
}
```

약은 `top1`에 `name, item_seq(품목기준코드), company, ingredients, type, form, strength`가 들어갑니다.

</details>

---

## 성능

학습에 쓰지 않은 실제 데이터로 평가했습니다.

| | 시험지 | 첫 번째 답 정답률 | 후보 20개 안 정답 | 확정 / 오확정 |
| --- | --- | --- | --- | --- |
| 병원 | 실제 광고 (내부, 비공개) | 143/156 (91.7%) | 99%+ | 84 / 2 |
| 병원 (처음 보는 광고만) | 내부 v5 30건 | 27/27 (100%) | | 15 / 0 |
| 약 | 실제 101건 (상자 앞뒤·약봉투·일본어 표기) | 73/76 (애매 5건 제외) | 100% | 49 / 0 |
| 일본 성분 연결 | 일본 일반약 성분 50개 | 50/50 | | |

**버전별 병원 정답률**

| 버전 | 바뀐 점 | 첫 번째 답 정답 |
| --- | --- | --- |
| v1.0.0 | 병원 dev6 + 약 B2 첫 배포 | 145/156 |
| v1.1.0 | 영문 약자 별칭 158곳 추가, 영어 낱말 가타카나 읽기, 재학습 | **150/156** |
| v1.2.1 | 일반 영어 낱말 오인식 수정, 되묻기 때 `maybe` 후보 추가 | 150/156 |
| v1.2.2 | 공개판: 민간 사이트 별칭 49건 제외(공공 출처만) | 143/156 |

> v1.2.2에서 숫자가 내려간 것은 모델이 나빠져서가 아니라, 공개 저장소에 **공공기관 자료만 남기려고 민간 사이트 별칭을 뺐기 때문**입니다. 모델 파일은 같습니다.

---

## 저장소 구성

```
chikumyeon_match/
  api.py            match_clinic · match_drug · warmup · drug_info · 성분 비교 함수
  clinic/           병원: 전처리 · 표기 변환 · 약자 읽기 · 지점 단서 · 후보 찾기
  drug/             약: 표기 변환 · 피처 · 순위 모델 · 약 정보 · 성분 연결
  models/clinic/    lightgbm.txt, calibration.json, card.json
  models/drug/      catboost.cbm, confidence.json, calibration.json, card.json
  data/clinic/      심평원 명단 + 공공 별칭, 역 좌표
  data/drug/        식약처 허가 제품, 보험코드, e약은요, 허가 효능효과
tests/              run_tests.py, 병원·약·성분 시험 케이스
examples/           quickstart.py, server.py (FastAPI)
```

모델 파일은 pickle이 아니라 각 라이브러리의 안전한 형식과 JSON이라, 내려받은 파일을 열어도 코드가 실행되지 않습니다.

---

## 설계 원칙

- **추측하지 않기**: 확률이 기준에 못 미치면 확정하지 않고 후보를 보여 주거나 되묻습니다.
- **확률을 믿을 수 있게**: 모델 점수를 Isotonic 보정으로 "실제로 맞을 확률"에 맞춰, 하나의 기준선으로 판정합니다.
- **규칙으로 한 번 더 막기**: 범위 밖 진료과, 영문 1~2글자 이름, 지점 단서가 안 맞는 경우는 확률이 높아도 확정하지 않습니다.
- **공공 데이터만**: 공개판에는 공공기관 자료만 넣고, 카드에 출처와 기준일을 밝힙니다.
- **개인정보 저장 안 함**: 모델은 글자만 받고, 받은 글자를 저장하지 않도록 권합니다. 약 이름도 건강 정보입니다.

## 알려진 한계

- 일본어로 소리가 같은 병원 이름(클림·크림 → クリム)은 글자만으로 구분할 수 없습니다.
- 이름을 바꿨거나 뜻으로 지은 이름(ダブルM → 민앤민)은 별칭으로 등록해야 찾습니다.
- 한자만 있는 약 이름, 영문자 한 글자로 갈리는 제품(판콜에스/에이)은 후보로만 나갑니다.
- 일본 현지 약은 한국 명단에 없으므로 "되묻기"가 정상입니다. 대신 성분표로 비슷한 한국 약을 찾습니다.
- 일본어 고정 문구는 원어민 검수 전 초안입니다.

---

## 문서

| 문서 | 내용 |
| --- | --- |
| [매칭 모델 1차 개발안](https://github.com/DigiMan-Hackathon-2026/docs/blob/main/韓国語/기획안/Doc2.5_Model_Plan.pdf) | 문제 정의와 모델 설계 |
| [매칭 모델 최종 보고서](https://github.com/DigiMan-Hackathon-2026/docs/blob/main/韓国語/기획안/Doc2.6_Model_Final_Report.pdf) | 실험 과정과 최종 결과 |
| [매칭 모델 입력 명세](https://github.com/DigiMan-Hackathon-2026/docs/blob/main/韓国語/기획안/Doc2.9_Model_Input_Spec.pdf) | VLM/OCR → 모델 입력 형식 |
| [모델 카드 원문](MODEL_CARD.md) | 전체 API, 데이터 출처, 버전 기록 |

## 데이터 출처

건강보험심사평가원(요양기관 개설현황, 병의원 좌표), 보건복지부(외국인환자 유치기관 현황), 한국보건산업진흥원·한국관광공사(의료관광 다국어 정보), 식품의약품안전처(의약품 허가정보, e약은요, 허가 효능효과), 강남구청·한국관광공사(병원 외국어 이름). 기준일과 이용 조건은 [모델 카드](MODEL_CARD.md#7-데이터-출처)에 있습니다.

---

## 만든 사람

| | |
| --- | --- |
| **허민영** [@Moomooti](https://github.com/Moomooti) | 매칭 모델 설계 · 데이터 구축 · 학습 · 평가 · Hugging Face 배포 |

DigiMan Hackathon 2026 「서울에 있는 일본인을 기쁘게 해 주세요」 출품작 [クリとも](https://github.com/DigiMan-Hackathon-2026)의 일부입니다.

코드는 MIT 라이선스이며, 데이터는 각 제공기관의 이용 조건을 따릅니다. 의료 판단이나 진단에 쓰는 도구가 아닙니다.
