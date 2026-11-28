"""약 매칭(B) 실험용 데이터셋. 기존 단서 14개 (ranker_b) + 글자 유사도 단서 5개.
- jw_name   : 읽은 이름 ↔ 제품명 Jaro-Winkler
- jw_brand  : 괄호·함량을 뗀 브랜드끼리 Jaro-Winkler
- ratio, partial, token_set : rapidfuzz 비율 (읽기 오류·업체명 붙음에 강함)
출력: out/exp/B_{train,val,test}.npz
"""
import os, json, re
import numpy as np, pandas as pd
from rapidfuzz.distance import JaroWinkler
from rapidfuzz import fuzz
from ranker_b import build, FEATS, pool, seq_i
from build_drug_data import norm, strip_paren

EXTRA = ['jw_name', 'jw_brand', 'ratio', 'partial', 'token_set', 'exact_name', 'cand_longer_by', 'compat_siblings']
name_n = [norm(x) for x in pool.name]
brand_n = [norm(re.sub(r'\d.*$', '', strip_paren(x))) for x in pool.name]
noparen = [norm(strip_paren(x)) for x in pool.name]
bkey = pool.brand_key.values


def extra(df, qid, cand):
    qn = [norm(q) for q in df['query']]
    qb = [norm(re.sub(r'\d.*$', '', strip_paren(q))) for q in df['query']]
    qr = list(df['query'])
    qp = [norm(strip_paren(q)) for q in df['query']]
    out = np.zeros((len(cand), len(EXTRA)))
    for r, (n, j) in enumerate(zip(qid, cand)):
        cp = noparen[j]
        out[r, :7] = [JaroWinkler.normalized_similarity(qn[n], name_n[j]), JaroWinkler.normalized_similarity(qb[n], brand_n[j]),
                      fuzz.ratio(qn[n], name_n[j]) / 100, fuzz.partial_ratio(qn[n], name_n[j]) / 100,
                      fuzz.token_set_ratio(qr[n], pool.name[j]) / 100,
                      float(bool(cp) and qp[n].endswith(cp)),            # 괄호 뺀 제품명이 그대로 들어 있음 (업체명 앞에 붙어도)
                      np.clip(len(cp) - len(qp[n]), -10, 10)]             # 후보가 더 길면 '플러스' 같은 덧붙은 제품일 수 있음
    return out


def add_compat(X, qid, cand):
    """같은 질의의 후보 중, 이 후보와 브랜드가 같고 함량·제형이 질의와 어긋나지 않는 다른 제품 수.
    0보다 크면 사진 정보만으로는 둘을 가를 수 없습니다."""
    st, fm = X[:, 4], X[:, 5]
    col = len(FEATS) + EXTRA.index('compat_siblings')
    df = pd.DataFrame({'q': qid, 'b': bkey[cand], 'ok': (st >= 0) & (fm >= 0)})
    cnt = df[df.ok].groupby(['q', 'b']).size()
    key = pd.MultiIndex.from_arrays([df.q, df.b])
    X[:, col] = np.maximum(cnt.reindex(key).fillna(0).values - df.ok.values, 0)
    return X


def main():
    q = pd.read_csv('out/drug_queries.csv', dtype=str).fillna('')
    parts = {'train': q[q.split == 'train'].sample(6000, random_state=1), 'val': q[q.split == 'val'], 'test': q[q.split == 'test']}
    for sp, d in parts.items():
        d = d.reset_index(drop=True)
        X, qid, y, cand = build(d)
        X = add_compat(np.hstack([X, extra(d, qid, cand)]), qid, cand)
        has = (d.gold_seq != 'NONE').values
        np.savez_compressed(f'out/exp/B_{sp}.npz', X=X, qid=qid, y=y, cand=cand, has=has, kind=d.transforms.values.astype(str),
                            dupe=d.brand_products.astype(int).values, query=d['query'].values.astype(str))
        print(sp, X.shape, 'recall', round(float(np.mean([y[qid == n].max() for n in range(len(d)) if has[n]])), 3))
    json.dump(FEATS + EXTRA, open('out/exp/B_features.json', 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
