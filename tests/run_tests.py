"""받은 모델이 배포한 결과와 똑같이 도는지 확인합니다.

    python tests/run_tests.py

1) 회귀 검사: 공개용 예시(병원 39건, 약 101건)에서 1등 답과 판정 카드가 기록과 같은지
   (병원 예시는 공개 목록 이름 + 직접 만든 광고 문구입니다. README 3장의 성능 숫자는 공개하지 않는 내부 시험지 기준입니다.)
2) 정확도: 병원·약 첫 번째 답 정답률, 오확정 수
라이브러리 버전이 달라 결과가 바뀌면 여기서 바로 드러납니다.
"""
import os, sys, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from chikumyeon_match import match_clinic, match_drug

T = os.path.join(ROOT, 'tests')
fail = 0

c = pd.read_csv(os.path.join(T, 'clinic_cases.csv'), dtype=str).fillna('')
t0 = time.time(); R = match_clinic(list(c['query'])); t = time.time() - t0
top = np.array([r['top1']['name'] for r in R]); card = np.array([r['card'] for r in R])
d1 = (top != c.expected_top1.values) | (card != c.expected_card.values)
ans = (c.kind == '정답').values; ok = c.expected_ok.str.lower().eq('true').values & ~d1
conf = card == '확인'
print(f'[병원] {len(c)}건, {t:.1f}초 | 기록과 다름 {d1.sum()}건 | 정답률 {ok[ans].sum()}/{ans.sum()} ({ok[ans].mean():.1%}) | '
      f'확정 {conf.sum()}건 중 오확정 {(conf & ((ans & ~ok) | (c.kind == "없음").values | ((c.kind == "브랜드").values & ~c.expected_brand_ok.str.lower().eq("true").values))).sum()}건')
fail += int(d1.sum())
for i in np.where(d1)[0][:10]:
    print('   다름:', c['query'][i][:40], '| 기록', c.expected_top1[i], c.expected_card[i], '| 지금', top[i], card[i])

d = pd.read_csv(os.path.join(T, 'drug_cases.csv'), dtype=str).fillna('')
t0 = time.time(); R = match_drug(list(d.front), [b or None for b in d.back]); t = time.time() - t0
seq = np.array([r['top1']['item_seq'] for r in R]); card = np.array([r['card'] for r in R])
d2 = (seq != d.expected_item_seq.values) | (card != d.expected_card.values)
golds = [set(a.split('|')) if a[:1].isdigit() else set() for a in d.answer]
has = np.array([bool(g) for g in golds]); M = (d.certainty != '애매').values
ok = np.array([s in g for s, g in zip(seq, golds)])
conf = card == '확인'; brand_q = d.answer.str.startswith('BRAND:').values
print(f'[약]   {len(d)}건, {t:.1f}초 | 기록과 다름 {d2.sum()}건 | 정답률(애매 제외) {ok[has & M].sum()}/{(has & M).sum()} | '
      f'확정 {conf[M].sum()}건 중 오확정 {(conf & ~ok & ~brand_q & M).sum()}건')
fail += int(d2.sum())
for i in np.where(d2)[0][:10]:
    print('   다름:', d.front[i][:40], '| 기록', d.expected_top1[i], d.expected_card[i], '| 지금', R[i]['top1']['name'], card[i])

print('통과' if fail == 0 else f'실패: 기록과 다른 결과 {fail}건 (requirements.txt 버전을 확인하세요)')
sys.exit(1 if fail else 0)
