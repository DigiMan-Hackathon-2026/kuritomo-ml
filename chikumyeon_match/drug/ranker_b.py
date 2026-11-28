"""매칭 모델 B (약) 학습: 후보 검색 → 단서 → LightGBM → 보정된 확률.

병원 모델 A와 같은 틀입니다. 약에서 다른 점:
- 단서에 함량·제형·성분·업체명 일치를 넣습니다 (같은 브랜드의 10mg/20mg을 가리는 단서)
- 후보는 정답을 모른 채 만듭니다: 글자 비교 상위 20개 + 상위 3개와 같은 브랜드의 다른 제품
- 처방전에 보험코드(EDI 9자리)가 읽히면 모델을 거치지 않고 코드로 바로 찾습니다 (edi_lookup.py)

출력: out/ranker_b.json, out/ranker_b.txt (모델), out/ranker_b_test_examples.csv
"""
import re, json, unicodedata
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from build_drug_data import norm, strip_paren, FORM_RE

K = 20
import os as _os
_DATA = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'data')
pool = pd.read_csv(_os.path.join(_DATA, 'drug', 'drug_pool.csv'), dtype=str).fillna('')
seq_i = {s: i for i, s in enumerate(pool.seq)}
bk = pool.brand_key.values
by_brand = pool.groupby('brand_key').indices
alias = pool.name.map(norm)
vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 3), sublinear_tf=True).fit(alias)
P = vec.transform(alias)


def strength_of(s):
    s = unicodedata.normalize('NFKC', str(s)).lower().replace('밀리그램', 'mg').replace('밀리그람', 'mg') \
        .replace('마이크로그램', 'μg').replace('그램', 'g').replace('밀리리터', 'ml').replace(' ', '')
    m = re.findall(r'(\d+(?:\.\d+)?)(mg|μg|mcg|g|ml|%|iu|단위)', strip_paren(s))
    return {f'{float(a):g}{u}' for a, u in m}


def form_of(s):
    m = re.search(FORM_RE, strip_paren(str(s)).replace('켑슐', '캡슐'))
    return m.group(0) if m else ''


def paren_of(s):
    m = re.search(r'\(([^()]*)\)\s*$', str(s))
    return norm(m.group(1)) if m else ''


cand_strength = [strength_of(x) for x in pool.name]
cand_form = pool.form.values
cand_paren = pool.paren.map(norm).values
entp_core = pool.entp.map(lambda s: norm(re.sub(r'\(주\)|㈜|주식회사|\(유\)|\(재\)', '', s))).values
nbrand = pool.brand_products.astype(int).values
is_rx = (pool.otc == '전문의약품').values.astype(float)
after = (pool.aftercare == 'True').values.astype(float)


def build(df):
    feats, qid, lab, cand = [], [], [], []
    for start in range(0, len(df), 1500):
        ch = df.iloc[start:start + 1500]
        S = (vec.transform(ch['query'].map(norm)) @ P.T).toarray()
        for r, (_, row) in enumerate(ch.iterrows()):
            s = S[r]
            top = list(np.argsort(-s)[:K])
            for j in top[:3]:                                    # 같은 브랜드 다른 제품도 후보로 (정답 모름)
                top += [x for x in by_brand[bk[j]] if x not in top][:4]
            c = np.array(top)
            q = row['query']; qn = norm(q)
            qs, qf, qp = strength_of(q), form_of(q), paren_of(q)
            hint = norm(row.get('ingr_hint', '') or '')
            st = np.array([0 if not qs else (1 if qs & cand_strength[j] else -1) for j in c])
            fm = np.array([0 if not qf else (1 if qf == cand_form[j] else -1) for j in c])
            pr = np.array([0 if not (qp or hint) else (1 if cand_paren[j] and (cand_paren[j] in qp + hint or (qp or hint) in cand_paren[j]) else -1) for j in c])
            en = np.array([1 if entp_core[j] and entp_core[j][:4] in qn else 0 for j in c])
            # 같은 브랜드 후보끼리의 순위: 함량이 없을 때 가장 흔히 쓰는 쪽을 고를 단서가 없으므로, 브랜드 안 순위만 줍니다
            sc = s[c]
            f = np.column_stack([sc, sc - sc.max(), (-sc).argsort().argsort(), np.full(len(c), sc.max()),
                                 st, fm, pr, en, np.log1p(nbrand[c]), is_rx[c], after[c],
                                 np.full(len(c), float(bool(qs))), np.full(len(c), float(bool(qf))),
                                 np.array([sum(bk[x] == bk[j] for x in c) for j in c])])
            g = seq_i.get(row['gold_seq'], -1)
            n = start + r
            feats.append(f); qid += [n] * len(c); lab += list(c == g); cand += list(c)
    return np.vstack(feats), np.array(qid), np.array(lab, int), np.array(cand)


FEATS = ['s_text', 'gap_text', 'rank_text', 'q_best', 'strength_match', 'form_match', 'ingredient_match',
         'company_in_query', 'log_brand_products', 'is_rx', 'aftercare', 'q_has_strength', 'q_has_form', 'same_brand_in_cands']


def top_of(model, X, qid):
    p = model.predict_proba(X)[:, 1]
    best = {}
    for i, q in enumerate(qid):
        if q not in best or p[i] > p[best[q]]:
            best[q] = i
    return p, best


def main():
    q = pd.read_csv('out/drug_queries.csv', dtype=str).fillna('')
    tr = q[q.split == 'train'].sample(6000, random_state=1).reset_index(drop=True)
    va = q[q.split == 'val'].reset_index(drop=True)
    te = q[q.split == 'test'].reset_index(drop=True)
    D = {k: (d, *build(d)) for k, d in [('train', tr), ('val', va), ('test', te)]}

    _, X, qi, y, c = D['train']
    model = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1).fit(X, y)

    def top1(split):
        d, X_, q_, y_, c_ = D[split]
        p, best = top_of(model, X_, q_)
        s1 = np.array([p[best[n]] for n in range(len(d))])
        pick = np.array([c_[best[n]] for n in range(len(d))])
        ok = np.array([pool.seq[pick[n]] == d.gold_seq[n] for n in range(len(d))])
        return d, s1, pick, ok

    dv, s1v, _, okv = top1('val')
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(s1v, okv)
    calv = iso.predict(s1v)
    thr = 0.85
    for t in np.round(np.arange(0.5, 0.99, 0.01), 2):
        if ((calv >= t) & ~okv).mean() < 0.01:
            thr = float(t); break

    d, s1, pick, ok = top1('test')
    cal = iso.predict(s1)
    has = (d.gold_seq != 'NONE').values
    # 규칙: 광고·처방전에 함량이 없고 같은 브랜드 제품이 여럿이면 '확인'으로 내지 않고 후보를 보여줍니다
    no_str = np.array([not strength_of(x) for x in d['query']])
    multi = np.array([nbrand[i] > 1 for i in pick])
    conf = (cal >= thr) & ~(no_str & multi)
    tf = d.transforms.str.split('+')
    by_t = pd.Series(ok[has], index=d.index[has]).groupby(tf[has].explode()).mean().round(3).to_dict() if False else \
        d[has].assign(ok=ok[has], t=tf[has]).explode('t').groupby('t').ok.mean().round(3).to_dict()
    miss = has & d.transforms.str.contains('함량 빠짐').values
    gold_code = d.gold_seq.map(lambda s: pool.edi_codes[seq_i[s]] != '' if s in seq_i else False).values
    res = {
        'features': FEATS, 'n_train_queries': len(tr), 'threshold_confirm': thr,
        'feature_importance': dict(zip(FEATS, map(int, model.feature_importances_))),
        'test_top1': round(float(ok[has].mean()), 3),
        'test_top1_by_transform': by_t,
        'test_top1_brand_multi': round(float(ok[has & (d.brand_products.astype(int) > 1).values].mean()), 3),
        'test_top1_aftercare': round(float(ok[has & (d.aftercare == 'True').values].mean()), 3),
        'test_confirmed_share': round(float(conf.mean()), 3),
        'test_confirmed_but_wrong_share': round(float((conf & ~ok).mean()), 4),
        'test_confirmed_precision': round(float(ok[conf].mean()), 4),
        'test_brand_level_top1': round(float((ok | np.array([gs in seq_i and bk[p] == bk[seq_i[gs]] for p, gs in zip(pick, d.gold_seq)]))[has].mean()), 3),
        'test_none_confirmed_share': round(float(conf[~has].mean()), 3),
        'missing_strength': {
            'n': int(miss.sum()), 'model_top1': round(float(ok[miss].mean()), 3),
            'model_confirmed_share': round(float(conf[miss].mean()), 3),
            'with_code_if_printed_top1': round(float((ok[miss] | gold_code[miss]).mean()), 3),
            'note': '코드가 찍힌 처방전이면 코드 길로 바로 확정 (코드 18,844개 모두 제품 하나)'},
    }
    ex = d.assign(pred=[pool.name[i] for i in pick], prob=cal.round(3),
                  card=np.where(conf, '확인', np.where((cal >= 0.5) | (no_str & multi), '후보 보여주기', '되묻기')), ok=ok)
    ex.sample(60, random_state=0)[['query', 'gold_name', 'transforms', 'pred', 'prob', 'card', 'ok']] \
        .to_csv('out/ranker_b_test_examples.csv', index=False, encoding='utf-8-sig')
    model.booster_.save_model('out/ranker_b.txt')
    json.dump(res, open('out/ranker_b.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
