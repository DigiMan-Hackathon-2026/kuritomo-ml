"""새 단서를 붙인 뒤 다시 채점합니다.

A  기존: 한글 상호 + 규칙 가타카나 + 규칙 로마자
B  A + 다국어 명단의 실제 영문·일본어 이름 (별칭 사전)
C  B + 광고에 적힌 동네/역과의 거리

거리 가중치 w는 합성 데이터 val 묶음에서 고르고, test 묶음과 실제 27건에는 그대로 씁니다.
출력: out/eval_v2.json, out/real_eval_v2.csv
"""
import re, json
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from build_match_data import core, REGION_JA
from translit import to_katakana, to_roman
from build_match_data import GENERIC, PLACE
from kana_roman import kana_to_roman, latin_key
import unicodedata

import os as _os
_DATA = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'data')
pool = pd.read_csv(_os.path.join(_DATA, 'clinic', 'clinic_pool.csv'), dtype=str).fillna('')
st = pd.read_csv(_os.path.join(_DATA, 'clinic', 'station_coords.csv')).set_index('station')
pool['xf'] = pd.to_numeric(pool.x, errors='coerce'); pool['yf'] = pd.to_numeric(pool.y, errors='coerce')

# 광고 속 동네·역 이름 → 기준 역 (심평원 교통정보로 만든 역 좌표)
PLACE_STATION = {'江南': ['강남역', '신논현역'], '新沙': ['신사역'], '狎鴎亭': ['압구정역', '압구정로데오역'],
                 '清潭': ['청담역', '압구정로데오역'], '弘大': ['홍대입구역'], '明洞': ['명동역', '을지로입구역'],
                 '瑞草': ['서초역', '교대역'], '蚕室': ['잠실역'], '梨泰院': ['이태원역'], '聖水': ['성수역'],
                 '論峴': ['논현역', '신논현역'], '駅三': ['역삼역'], '新村': ['신촌역'], '建大': ['건대입구역'],
                 '汝矣島': ['여의도역'], '鍾路': ['종각역', '종로3가역'], '蚕院': ['잠원역'],
                 '강남': ['강남역', '신논현역'], '홍대': ['홍대입구역'], '명동': ['명동역'], '청담': ['청담역'],
                 '압구정': ['압구정역'], '신사': ['신사역'], 'gangnam': ['강남역', '신논현역'], 'hongdae': ['홍대입구역'],
                 'myeongdong': ['명동역'], 'cheongdam': ['청담역'], 'apgujeong': ['압구정역'], 'sinsa': ['신사역']}
JA_TO_GU = {v: k for k, v in REGION_JA.items()}
GU_XY = pool.groupby('sigungu')[['xf', 'yf']].median()
PLACE_RE = re.compile('|'.join(sorted(PLACE_STATION, key=len, reverse=True)), re.I)


def place_points(query, hint):
    """광고 글 속 지명을 먼저, 없으면 지역 힌트를 씁니다. 역 좌표가 없으면 구 중심."""
    m = PLACE_RE.search(query)
    key = m.group(0).lower() if m else (hint or '')
    key = key if key in PLACE_STATION else (m.group(0) if m else hint)
    pts = [tuple(st.loc[s, ['x', 'y']]) for s in PLACE_STATION.get(key, []) if s in st.index]
    if not pts and key in JA_TO_GU and JA_TO_GU[key] in GU_XY.index:
        pts = [tuple(GU_XY.loc[JA_TO_GU[key]])]
    return pts


def km(x1, y1, x2, y2):
    return np.hypot((x1 - x2) * 88.2, (y1 - y2) * 111.0)   # 서울 위도에서 경도 1도 ≈ 88km


def dist_to(pts):
    if not pts:
        return None
    d = np.min([km(pool.xf.values, pool.yf.values, x, y) for x, y in pts], axis=0)
    return np.nan_to_num(d, nan=20.0)


# 검색용 이름표 세 가지
pool['brand_core'] = pool.brand   # (시험: 지역 접두어 떼기 → 실제 데이터에서 효과 없어 되돌림)
f_rule = (pool.brand + ' ' + pool.brand.map(to_katakana) + ' ' + pool.brand.map(to_roman)).map(core)
f_en = pool.alias_en.map(lambda s: core(s) if s else '')
f_ja = pool.alias_ja.map(lambda s: core(s) if s else '')
vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 3), sublinear_tf=True).fit(f_rule)
M_rule = vec.transform(f_rule)

# 별칭은 '로마자 공간'에서 비교합니다: 광고의 가타카나 → 로마자, 영문 별칭 → 같은 규칙으로 정리
EN_GEN = re.compile(r"(plastic|surgery|aesthetic|dermatolog\w*|skin|clinic|hospital|center|centre|medical|cosmetic|"
                    r"gangnam|cheongdam|apgujeong|sinsa|myeongdong|hongdae|seoul|branch|women'?s|global|korea)", re.I)


def q_latin(q):
    s = unicodedata.normalize('NFKC', str(q)).lower()
    s = PLACE.sub('', GENERIC.sub('', s))
    return latin_key(EN_GEN.sub('', kana_to_roman(s.upper()).lower()))


def a_latin(a):
    return ' '.join(latin_key(EN_GEN.sub('', x)) for x in str(a).split(' / ') if x)


lat_docs = pool.alias_en.map(a_latin) + ' ' + pool.alias_ja.map(lambda s: latin_key(kana_to_roman(s)) if s else '')
has_alias = (lat_docs.str.strip() != '').values
vec_l = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3), sublinear_tf=True).fit(lat_docs[has_alias])
M_lat = vec_l.transform(lat_docs)
LAMBDA = 0.6


def scores(queries, use_alias):
    S = (vec.transform([core(q) for q in queries]) @ M_rule.T).toarray()
    if use_alias:
        L = (vec_l.transform([q_latin(q) for q in queries]) @ M_lat.T).toarray()
        S = np.maximum(S, LAMBDA * L)
    return S


def rank_all(df, use_alias, w):
    S = scores(df['query'].tolist(), use_alias)
    out = []
    for i, (_, r) in enumerate(df.iterrows()):
        s = S[i].copy()
        top = np.argsort(-s)[:20]                       # 1단계: 후보 20개
        if w:
            d = dist_to(place_points(r['query'], r.get('region_hint', '')))
            if d is not None:
                s[top] = s[top] + w * np.exp(-d[top] / 1.0)   # 2단계: 가까울수록 가산
        top = top[np.argsort(-s[top])]
        out.append(top)
    return out, S


def gold_idx(df):
    if 'gold_ykiho' in df:
        m = {k: i for i, k in enumerate(pool.ykiho)}
        return [[m[g]] if g in m else [] for g in df.gold_ykiho]
    return [pool.index[(pool.name == r.gold_name) & (pool.sigungu == r.gold_sigungu)].tolist() for _, r in df.iterrows()]


def score(df, use_alias, w):
    tops, _ = rank_all(df, use_alias, w)
    g = gold_idx(df)
    top1 = np.array([bool(gi) and t[0] in gi for t, gi in zip(tops, g)])
    top20 = np.array([bool(set(t) & set(gi)) for t, gi in zip(tops, g)])
    return top1, top20, tops


if __name__ == '__main__':
    q = pd.read_csv('out/match_queries.csv', dtype=str).fillna('')
    q = q[q.gold_ykiho != 'NONE']
    val = q[q.split == 'val'].sample(800, random_state=0)
    test = q[q.split == 'test']
    real = pd.read_csv('real_ad_testset.csv', dtype=str).fillna('')

    # w 고르기: val에서 같은 브랜드 문제 + 전체를 함께 봅니다
    grid = [0, 0.05, 0.1, 0.15, 0.2, 0.3]
    val_res = {}
    for w in grid:
        t1, _, _ = score(val, True, w)
        val_res[w] = round(float(t1.mean()), 4)
    best_w = max(grid, key=lambda w: (val_res[w], -w))

    res = {'w_grid_val_top1': val_res, 'chosen_w': best_w}
    for name, ua, w in [('A_기존', False, 0), ('B_별칭', True, 0), ('C_별칭+거리', True, best_w)]:
        t1, t20, _ = score(test, ua, w)
        same = test.brand_dupes.astype(int).values > 1
        ja = test.transforms.str.contains('일본어').values
        r1, r20, tops = score(real, ua, w)
        res[name] = {'synthetic_test_top1': round(float(t1.mean()), 3),
                     'synthetic_same_brand_top1': round(float(t1[same].mean()), 3),
                     'synthetic_japanese_top1': round(float(t1[ja].mean()), 3),
                     'real27_top1': round(float(r1.mean()), 3), 'real27_top20': round(float(r20.mean()), 3)}
        if name.startswith('C'):
            g = gold_idx(real)
            real_out = real[['ad_id', 'query', 'region_hint', 'gold_name', 'gold_sigungu']].copy()
            real_out['top1'] = [f'{pool.name[t[0]]} ({pool.sigungu[t[0]]})' for t in tops]
            real_out['top1_alias_en'] = [pool.alias_en[t[0]] for t in tops]
            real_out['gold_rank'] = [next((k + 1 for k, j in enumerate(t) if j in gi), None) for t, gi in zip(tops, g)]
            real_out.to_csv('out/real_eval_v2.csv', index=False, encoding='utf-8-sig')
            print(real_out.to_string())

    # 실제 27건에서 w를 바꿔 보면 (참고용, 고르는 데는 안 씀)
    res['real27_top1_by_w'] = {w: round(float(score(real, True, w)[0].mean()), 3) for w in grid}
    json.dump(res, open('out/eval_v2.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
