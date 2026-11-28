"""매칭 모델 A 4차 디벨롭 (v4 연습용으로만 확인, 최종용은 봉인).

추가 단서: 자음 뼈대(skeleton)
- 일본어 가타카나 외래어(ドレス, クラスワン, プランナー)와 한국어 외래어(드레스, 클래스원, 플래너)는
  모음·장음이 다르게 붙지만 자음 순서는 거의 같습니다.
- 로마자로 바꾼 뒤 모음을 빼고, 서로 헷갈리는 소리(l/r, b/p/v/f, z/j, k/g, t/d)를 한 글자로 묶어 비교합니다.
학습 데이터·보정 기준은 3차와 같음(합성 + v3 실제 쌍, 합성 val로 기준값). v4는 학습에 쓰지 않습니다.
"""
import re, json, numpy as np, pandas as pd, joblib, os
from rapidfuzz.distance import JaroWinkler
import dev3
from dev3 import (pool, make_index, alias_from, build, top1, SOURCES, syn, real, lgbm, BG, ykiho_idx, lat_rule, N)
from eval_v2 import q_latin

SUB = str.maketrans({'l': 'r', 'p': 'b', 'v': 'b', 'f': 'b', 'j': 'z', 'g': 'k', 'd': 't', 'c': 'k', 'q': 'k', 'x': 's'})


def skel(s):
    s = re.sub(r'[^a-z]', '', str(s).lower()).translate(SUB)
    s = re.sub(r'[aeiouyhw]', '', s)
    return re.sub(r'(.)\1+', r'\1', s)


def vowel_key(s):
    return re.sub(r'[^aeiou]', '', str(s).lower())


cand_lat = [[x for x in [lat_rule[j]] if x] for j in range(N)]
FEATS4 = dev3.FEATS + ['skel_eq', 'skel_jw', 'skel_len']


def build4(df, idx, use_hanja=True):
    X, q, y, c = build(df, idx, use_hanja)
    qs = df['query'].astype(str).tolist()
    qsk = [skel(q_latin(x)) for x in qs]
    qv = [vowel_key(q_latin(x)) for x in qs]
    extra = np.zeros((len(c), 3))
    for k, (qi, j) in enumerate(zip(q, c)):
        a = qsk[qi]
        keys = cand_lat[j] + idx['lat_list'][j]
        sk = [skel(x) for x in keys if x]
        if a and sk:
            eq = max(float(a == s and len(a) >= 2) for s in sk)
            if not eq and len(a) < 2:   # 자음이 거의 없는 이름(アウア): 모음 열로 비교
                eq = float(any(vowel_key(x) == qv[qi] for x in keys if x))
            extra[k] = [eq, max(JaroWinkler.normalized_similarity(a, s) for s in sk), len(a)]
    return np.hstack([X, extra]), q, y, c


def skel_rerank(X, s):
    """자음 뼈대가 정확히 같고(자음 3개 이상) 그런 후보가 있으면 위로 올림. 확률은 건드리지 않음."""
    return s + 1.0 * ((X[:, -3] == 1) & (X[:, -1] >= 3))


def train(path='out/dev4/final_A.joblib'):
    from sklearn.isotonic import IsotonicRegression
    idx = make_index(alias_from(SOURCES))
    Xt, qt, yt, ct = build4(syn['train'], idx)
    n_syn = len(yt)
    for S2 in SOURCES:
        idx2 = make_index(alias_from([s for s in SOURCES if s != S2]))
        Xr, qr, yr, cr = build4(real[real.src == S2].reset_index(drop=True), idx2)
        Xt = np.vstack([Xt, Xr]); yt = np.concatenate([yt, yr])
    w = np.r_[np.ones(n_syn), np.full(len(yt) - n_syn, 3.0)]
    m = lgbm().fit(Xt, yt, sample_weight=w)
    Xv, qv, yv, cv = build4(syn['val'], idx)
    sv, okv, cvv, _ = top1(m.predict_proba(Xv)[:, 1], qv, yv, cv)
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(sv, okv)
    thr = float(next((t for t in np.arange(0.5, 1.0, 0.005) if ((iso.predict(sv) >= t) & ~okv).mean() < 0.005), 1.0))
    gold_v = [ykiho_idx.get(g, -1) for g in syn['val'].gold_ykiho]
    bok = np.array([g >= 0 and BG[p] == BG[g] for p, g in zip(cvv, gold_v)])
    iso_b = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(sv, bok)
    thr_b = float(next((t for t in np.arange(0.5, 1.0, 0.005) if ((iso_b.predict(sv) >= t) & ~bok).mean() < 0.005), 1.0))
    card = {'features': FEATS4, 'threshold_confirm': thr, 'threshold_brand_confirm': thr_b, 'threshold_candidates': 0.5,
            'aliases_from': SOURCES, 'n_real_pairs': int(len(yt) - n_syn), 'query_clean': 'query_clean.clean_query',
            'synthetic_val_top1': round(float(okv.mean()), 4)}
    joblib.dump({'model': m, 'isotonic': iso, 'isotonic_brand': iso_b, 'card': card}, path)
    json.dump(card, open(path.replace('.joblib', '_card.json'), 'w'), ensure_ascii=False, indent=1)
    print(card)


if __name__ == '__main__':
    for q, k in [('ドレス', '드레스'), ('クラスワン', '클래스원'), ('プランナー', '플래너'), ('バランスラボ', '밸런스랩')]:
        from translit import to_roman
        from kana_roman import latin_key
        print(q, skel(q_latin(q)), skel(latin_key(to_roman(k))))
    train()
