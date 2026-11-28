"""매칭 모델 A 6차 (5차 + 한국어 외래어→일본식 외래어 별칭)
원래 5차 설명:: '영어 이름을 일본어로 적은' 표기를 학습.

- 병원 명단의 공식 영어 별칭(alias_en, 관광공사·병원 자료) → 외래어식 가타카나(loanword_kana)
- (1) 검색 색인의 별칭으로 추가  (2) 그 가타카나로 만든 합성 질문을 학습·보정(val)에 추가
- v4 시험지는 학습·기준값에 쓰지 않음 (별칭은 시험지와 무관한 기존 공식 자료에서만 만듦)
"""
import re, json, os, numpy as np, pandas as pd, joblib
from sklearn.isotonic import IsotonicRegression
import dev3
from dev3 import pool, make_index, alias_from, top1, SOURCES, syn, real, lgbm, BG, ykiho_idx, N
import dev4
from loanword_kana import english_brand_kana, hangul_loan_kana

rng = np.random.default_rng(6)
LW = {}
for i in range(N):
    a = str(pool.alias_en[i] or '')
    if a and a != 'nan':
        ks = english_brand_kana(a)
        if ks:
            LW[i] = ks
# 6차: 영어 별칭이 없어도, 한국어 외래어 표기(브랜드)에서 일본식 외래어 표기를 근사
for i in range(N):
    ks = hangul_loan_kana(str(pool.brand[i]))
    if ks:
        LW[i] = list(dict.fromkeys(LW.get(i, []) + ks))

SUFFIX = ['クリニック', '医院', '美容外科', '美容外科医院', '皮膚科', ' クリニック', '']
lw_rows = []
for i, ks in LW.items():
    for k in rng.choice(ks, size=min(2, len(ks)), replace=False):
        lw_rows.append({'query': k + rng.choice(SUFFIX), 'gold_ykiho': pool.ykiho[i], 'region_hint': '', 'kind': '외래어 합성',
                        'split': 'val' if rng.random() < 0.2 else 'train'})
LWQ = pd.DataFrame(lw_rows)


def index_with_lw(srcs):
    ex = alias_from(srcs)
    for i, ks in LW.items():
        ex.setdefault(i, []).extend(ks)
    return make_index(ex)


def train(path='out/dev6/final_A.joblib'):
    idx = index_with_lw(SOURCES)
    tr = pd.concat([syn['train'], LWQ[LWQ.split == 'train']], ignore_index=True)
    va = pd.concat([syn['val'], LWQ[LWQ.split == 'val']], ignore_index=True)
    Xt, qt, yt, ct = dev4.build4(tr, idx)
    n_syn = len(yt)
    for S2 in SOURCES:
        idx2 = index_with_lw([s for s in SOURCES if s != S2])
        Xr, qr, yr, cr = dev4.build4(real[real.src == S2].reset_index(drop=True), idx2)
        Xt = np.vstack([Xt, Xr]); yt = np.concatenate([yt, yr])
    w = np.r_[np.ones(n_syn), np.full(len(yt) - n_syn, 3.0)]
    m = lgbm().fit(Xt, yt, sample_weight=w)
    Xv, qv, yv, cv = dev4.build4(va, idx)
    sv, okv, cvv, _ = top1(m.predict_proba(Xv)[:, 1], qv, yv, cv)
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(sv, okv)
    thr = float(next((t for t in np.arange(0.5, 1.0, 0.005) if ((iso.predict(sv) >= t) & ~okv).mean() < 0.005), 1.0))
    gold_v = [ykiho_idx.get(g, -1) for g in va.gold_ykiho]
    bok = np.array([g >= 0 and BG[p] == BG[g] for p, g in zip(cvv, gold_v)])
    iso_b = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(sv, bok)
    thr_b = float(next((t for t in np.arange(0.5, 1.0, 0.005) if ((iso_b.predict(sv) >= t) & ~bok).mean() < 0.005), 1.0))
    nlw = len(LWQ[LWQ.split == 'val'])
    card = {'features': dev4.FEATS4, 'threshold_confirm': thr, 'threshold_brand_confirm': thr_b, 'threshold_candidates': 0.5,
            'aliases_from': SOURCES + ['alias_en→가타카나'], 'n_loanword_clinics': len(LW), 'n_loanword_queries': len(LWQ),
            'n_real_pairs': int(len(yt) - n_syn), 'val_top1_synthetic': round(float(okv[:len(okv) - nlw].mean()), 4),
            'val_top1_loanword': round(float(okv[len(okv) - nlw:].mean()), 4)}
    joblib.dump({'model': m, 'isotonic': iso, 'isotonic_brand': iso_b, 'card': card}, path)
    json.dump(card, open(path.replace('.joblib', '_card.json'), 'w'), ensure_ascii=False, indent=1)
    print(card)


if __name__ == '__main__':
    print('외래어 별칭이 생긴 병원:', len(LW), '합성 질문:', len(LWQ))
    train()
