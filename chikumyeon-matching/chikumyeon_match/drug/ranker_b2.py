"""약 매칭 B, 2판: 일본어(가타카나) 표기를 읽도록 넓힌 모델.

바뀐 점 (병원 A의 dev5·dev6에서 효과가 컸던 방법을 약에 옮김)
1) 소리 뼈대(skel_b): 가타카나와 한글 이름을 같은 로마자 뼈대로 바꿔 비교 → 후보 검색과 단서 's_skel'
2) 일본어 제형·단위 말(錠·内服液·ミリグラム …)을 한국어로 바꿔 함량·제형 단서가 그대로 쓰이게 함
3) 합성 일본어 연습 문제: 같은 학습/검증/시험 분할(브랜드 단위)을 지키며, 한글 브랜드 → 가타카나(kana_gen_b)
   + 명단에 없는 화장품풍 가타카나 이름(정답 없음)
4) 단서 'q_is_jp' 추가, 확신 모델 입력에도 넣음
실제 시험지는 학습에 쓰지 않습니다.
출력: out/b2/B2_model.joblib, out/b2/B2_card.json
"""
import os, re, json, random, joblib
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from ranker_b import pool, seq_i, bk, by_brand, vec, P, strength_of, form_of, paren_of, cand_strength, cand_form, \
    cand_paren, entp_core, nbrand, is_rx, after, FEATS
from build_drug_data import norm, FORM_RE, STRENGTH_RE
from feats_b import extra, add_compat, EXTRA
from skel_b import skeleton, jp_forms_to_ko, has_kana
from kana_gen_b import brand_to_kana, JP_OF_FORM

K = 20
FEATS2 = FEATS + EXTRA + ['s_skel', 'q_is_jp']
from skel_b import hangul_variants
HANGUL = re.compile(r'[가-힣]')
_var, _own = [], []
for i, (b, n) in enumerate(zip(pool.brand, pool.name)):
    for v in hangul_variants(b or n):
        _var.append(skeleton(v)); _own.append(i)
svec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3), sublinear_tf=True).fit(_var)
_SPV = svec.transform(_var)
_own = np.array(_own)


def skel_sim(qs):
    """질의 뼈대 ↔ 명단(변형 포함) 뼈대, 제품마다 가장 높은 값."""
    M = (svec.transform(qs) @ _SPV.T).toarray()
    out = np.zeros((len(qs), len(pool)))
    np.maximum.at(out.T, _own, M.T)
    return out


def q_skel(q_ko):
    s = re.sub(STRENGTH_RE, ' ', q_ko)
    s = re.sub(f'({FORM_RE})', ' ', s)
    return skeleton(s)


def build2(df):
    """df: query, ingr_hint, gold_seq. 일본어 질의는 한글 비교와 소리 뼈대 비교 중 높은 쪽으로 후보를 뽑습니다."""
    df = df.reset_index(drop=True)
    qko = df['query'].map(jp_forms_to_ko)
    jp = df['query'].map(has_kana).values
    use_sk = ~df['query'].map(lambda s: bool(HANGUL.search(s))).values      # 한글이 있으면 한글 비교만 (괄호 속 한국어 표기)
    feats, qid, lab, cand, sk_all = [], [], [], [], []
    for start in range(0, len(df), 1500):
        idx = range(start, min(start + 1500, len(df)))
        S = (vec.transform(qko.iloc[list(idx)].map(norm)) @ P.T).toarray()
        SK = skel_sim([q_skel(qko[i]) for i in idx])
        for r, n in enumerate(idx):
            s = np.maximum(S[r], SK[r]) if use_sk[n] else S[r]
            top = list(np.argsort(-s)[:K])
            for j in top[:3]:
                top += [x for x in by_brand[bk[j]] if x not in top][:4]
            c = np.array(top)
            q = qko[n]; qn = norm(q)
            qs, qf, qp = strength_of(q), form_of(q), paren_of(q)
            hint = norm(df.loc[n].get('ingr_hint', '') or '')
            st = np.array([0 if not qs else (1 if qs & cand_strength[j] else -1) for j in c])
            fm = np.array([0 if not qf else (1 if qf == cand_form[j] else -1) for j in c])
            pr = np.array([0 if not (qp or hint) else (1 if cand_paren[j] and (cand_paren[j] in qp + hint or (qp or hint) in cand_paren[j]) else -1) for j in c])
            en = np.array([1 if entp_core[j] and entp_core[j][:4] in qn else 0 for j in c])
            sc = s[c]
            f = np.column_stack([sc, sc - sc.max(), (-sc).argsort().argsort(), np.full(len(c), sc.max()),
                                 st, fm, pr, en, np.log1p(nbrand[c]), is_rx[c], after[c],
                                 np.full(len(c), float(bool(qs))), np.full(len(c), float(bool(qf))),
                                 np.array([sum(bk[x] == bk[j] for x in c) for j in c])])
            g = seq_i.get(df.loc[n, 'gold_seq'], -1)
            feats.append(f); qid += [n] * len(c); lab += list(c == g); cand += list(c); sk_all += list(SK[r][c])
    X, qid, y, cand = np.vstack(feats), np.array(qid), np.array(lab, int), np.array(cand)
    dko = df.assign(query=qko)
    X = add_compat(np.hstack([X, extra(dko, qid, cand)]), qid, cand)
    X = np.hstack([X, np.array(sk_all)[:, None], jp[qid][:, None].astype(float)])
    return X, qid, y, cand


# ---------- 합성 일본어 문제 ----------
COSME = ['クリーム', 'アンプル', 'セラム', 'パッド', 'マスク', 'バーム', 'ローション', 'エッセンス', 'パッチ', 'ドリンク', 'トナー']
NONSENSE = '가나다라마바사아자차카타파하리네오수미보도로케시'


def jp_synth(rows, rng, n_none):
    out = []
    for _, r in rows.iterrows():
        j = seq_i.get(r.gold_seq)
        if j is None:
            continue
        b = pool.brand[j] or pool.name[j]
        b = re.sub(r'[\d/]+$', '', re.sub(f'({FORM_RE})$', '', b)) or b
        k = brand_to_kana(b, rng)
        form = pool.form[j]
        tail = rng.choice(JP_OF_FORM.get(form, [''])) if rng.random() < 0.7 else ''
        st = ''
        if pool.strength[j] and rng.random() < 0.35:
            m = re.match(r'([\d.]+)\s*(밀리그램|밀리그람|mg)', pool.strength[j])
            if m:
                st = m.group(1) + rng.choice(['mg', 'ミリグラム'])
        q = k + (' ' if rng.random() < 0.3 else '') + tail + st
        if rng.random() < 0.15:
            q += f'({b})'
        out.append({'query': q, 'ingr_hint': '', 'gold_seq': r.gold_seq})
    for _ in range(n_none):
        w = ''.join(rng.choice(NONSENSE) for _ in range(rng.randint(2, 4)))
        out.append({'query': brand_to_kana(w, rng) + rng.choice(COSME), 'ingr_hint': '', 'gold_seq': 'NONE'})
    return pd.DataFrame(out)


def per_query(X, qid, y, score, n):
    rows = []
    for i in range(n):
        m = np.where(qid == i)[0]
        o = m[np.argsort(-score[m])]
        s1 = score[o[0]]; s2 = score[o[1]] if len(o) > 1 else s1 - 1
        x = X[o[0]]
        rows.append({'s1': s1, 'gap': s1 - s2, 'ok': bool(y[o[0]]), 'pick': o[0], 'q_has_strength': x[11],
                     'same_brand_in_cands': x[13], 'log_brand_products': x[8], 'compat_siblings': x[21],
                     'q_is_jp': x[FEATS2.index('q_is_jp')], 's_skel': x[FEATS2.index('s_skel')]})
    return pd.DataFrame(rows)


CONF_IN = ['s1', 'gap', 'q_has_strength', 'same_brand_in_cands', 'log_brand_products', 'compat_siblings', 'q_is_jp']


def main():
    from catboost import CatBoostClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.isotonic import IsotonicRegression
    rng = random.Random(7)
    q = pd.read_csv('out/drug_queries.csv', dtype=str).fillna('')
    sets = {}
    for sp, n_ko, n_jp, n_none in [('train', 6000, 2500, 400), ('val', None, 700, 120), ('test', None, 700, 120)]:
        ko = q[q.split == sp]
        ko = ko.sample(n_ko, random_state=1) if n_ko else ko
        has = ko[ko.gold_seq != 'NONE']
        jp = jp_synth(has.sample(n_jp, random_state=2), rng, n_none)
        d = pd.concat([ko[['query', 'ingr_hint', 'gold_seq']], jp], ignore_index=True)
        sets[sp] = (d, *build2(d))
        print(sp, len(d), 'jp', len(jp), 'recall', round(float(np.mean([sets[sp][3][sets[sp][2] == i].max() for i in range(len(d)) if d.gold_seq[i] != 'NONE'])), 3))
    d, X, qi, y, c = sets['train']
    model = CatBoostClassifier(iterations=500, learning_rate=0.08, depth=6, verbose=0, thread_count=2, random_seed=0).fit(X, y)
    Q = {}
    for sp in ('val', 'test'):
        d, X, qi, y, c = sets[sp]
        Q[sp] = per_query(X, qi, y, model.predict_proba(X)[:, 1], len(d)).assign(has=(d.gold_seq != 'NONE').values,
                                                                                   jp=d['query'].map(has_kana).values)
    qv, qt = Q['val'], Q['test']
    conf = make_pipeline(StandardScaler(), LogisticRegression(C=10)).fit(qv[CONF_IN].values, qv.ok.values.astype(int))
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(conf.predict_proba(qv[CONF_IN].values)[:, 1], qv.ok.values)
    cal = lambda qq: iso.predict(conf.predict_proba(qq[CONF_IN].values)[:, 1])
    pv, pt = cal(qv), cal(qt)
    def pick(mask):                      # 한국어·일본어 각각 '틀린 확인' 0.5% 미만이 되는 기준 중 높은 쪽
        for t in np.round(np.arange(0.5, 1.0, 0.005), 3):
            if ((pv[mask] >= t) & ~qv.ok.values[mask]).mean() < 0.005:
                return float(t)
        return 1.0
    thr = max(pick(~qv.jp.values), pick(qv.jp.values))
    def rep(qq, p):
        h = qq.has.values
        return {'top1': round(float(qq.ok[h].mean()), 4), 'confirmed': round(float((p >= thr).mean()), 4),
                'confirmed_wrong': round(float(((p >= thr) & ~qq.ok.values).mean()), 4),
                'none_confirmed': round(float(((p >= thr) & ~h).mean()), 4)}
    card = {'task': 'B2', 'model': 'catboost', 'features': FEATS2, 'confidence_inputs': CONF_IN, 'threshold_confirm': thr,
            'threshold_candidates': 0.5, 'test_all': rep(qt, pt),
            'test_korean': rep(qt[~qt.jp], pt[~qt.jp.values]), 'test_japanese_synth': rep(qt[qt.jp], pt[qt.jp.values])}
    os.makedirs('out/b2', exist_ok=True)
    joblib.dump({'model': model, 'confidence_model': conf, 'isotonic': iso, 'confidence_inputs': CONF_IN, 'card': card}, 'out/b2/B2_model.joblib')
    json.dump(card, open('out/b2/B2_card.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in card.items() if k != 'features'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
