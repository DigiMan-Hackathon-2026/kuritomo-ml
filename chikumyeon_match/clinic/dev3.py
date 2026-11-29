"""매칭 모델 A 3차 디벨롭: 한자 읽기 · 공식 다국어 별칭 · 실제 쌍 학습 · 브랜드 확인 카드.

공정하게 재는 법 (출처 하나 빼기)
- 공개 목록 출처 3개: 강남구청 / 관광공사 일본어 / 관광공사 영어 (v1.2.2부터 Creatrip 제외)
- 출처 S를 잴 때는 별칭 사전과 실제 학습 쌍을 'S가 아닌 출처'에서만 가져옵니다.
- 보정·기준값은 합성 val에서만 고릅니다 (실제 데이터로 기준을 고르지 않음).

비교하는 구성
  base   : 지금 최종 (합성 학습, 단서 22개)
  +hanja : 한자를 한국어 음으로 읽은 검색 채널 + 단서
  +alias : + 공식 다국어 이름(다른 출처)을 별칭으로
  +real  : + 실제 쌍(다른 출처)을 학습에 추가
출력: out/dev3/results.json, out/dev3/per_query.csv
"""
import os, re, json, unicodedata
import numpy as np, pandas as pd
import hanja
import lightgbm as lgb
from rapidfuzz.distance import JaroWinkler
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from eval_v2 import pool, vec, M_rule, core, q_latin, a_latin, place_points, dist_to, has_alias as has_alias_base
from kana_roman import kana_to_roman, latin_key
from translit import to_katakana, to_roman
from build_match_data import GENERIC, PLACE
from scope_rule import OUT_OF_SCOPE

rng = np.random.default_rng(0)
K = 15
N = len(pool)
ykiho_idx = {k: i for i, k in enumerate(pool.ykiho)}
dupes = pool.brand_dupes.astype(int).values
kana_key = [core(to_katakana(b, voiced=True, long=True)) for b in pool.brand]
hangul_key = [core(b) for b in pool.brand]
lat_rule = [latin_key(to_roman(b)) for b in pool.brand]

# ---------- 1. 한자 읽기 ----------
KANJI = re.compile(r'[一-鿿]+')
DUEUM = {'량': '양', '려': '여', '례': '예', '료': '요', '류': '유', '리': '이', '라': '나', '로': '노', '뢰': '뇌', '루': '누', '르': '느', '녀': '여', '뇨': '요', '니': '이'}


def hanja_read(q):
    """일본어 이름 속 한자를 한국어 한자음으로 (光→광, 道谷良才→도곡양재). 한자가 없으면 ''."""
    s = unicodedata.normalize('NFKC', str(q))
    s = GENERIC.sub('', s)          # 皮膚科·整形外科 같은 흔한 말은 먼저 뗌
    runs = KANJI.findall(s)
    if not runs:
        return ''
    out = []
    for r in runs:
        h = hanja.translate(r, 'substitution')
        h = re.sub(r'[一-鿿]', '', h)
        # 두음법칙: 단어 첫 글자와, 두 글자 지명 묶음의 둘째 단어 첫 글자(양재)에 적용
        h = ''.join(DUEUM.get(c, c) if i in (0, 2) else c for i, c in enumerate(h))
        out.append(h)
    return ' '.join(x for x in out if x)


hj_docs = pool.brand.map(lambda b: re.sub(r'\s', '', b))
hj_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 2), sublinear_tf=True).fit(hj_docs)
M_hj = hj_vec.transform(hj_docs)


# ---------- 2. 별칭 사전 (출처별) ----------
def make_index(extra):
    """extra: {pool idx: [별칭 문자열]} → 로마자·원문 검색 색인과 별칭 목록."""
    ex_lat = {i: ' '.join(latin_key(kana_to_roman(unicodedata.normalize('NFKC', a))) if re.search(r'[゠-ヿ]', a)
                         else latin_key(a) for a in v) for i, v in extra.items()}
    lat_docs = [(a_latin(pool.alias_en[i]) + ' ' + (latin_key(kana_to_roman(pool.alias_ja[i])) if pool.alias_ja[i] else '')
                 + ' ' + ex_lat.get(i, '')).strip() for i in range(N)]
    hasal = np.array([bool(d) for d in lat_docs])
    vl = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3), sublinear_tf=True).fit([d for d in lat_docs if d] or ['x'])
    raw_docs = [(pool.brand[i] + ' ' + pool.alias_en[i] + ' ' + pool.alias_ja[i] + ' ' + ' '.join(extra.get(i, []))).lower().strip()
                for i in range(N)]
    vr = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3), sublinear_tf=True).fit(raw_docs)
    ex_core = {i: [core(a) for a in v] for i, v in extra.items()}
    return {'vl': vl, 'ML': vl.transform(lat_docs), 'vr': vr, 'MR': vr.transform(raw_docs), 'has_alias': hasal,
            'lat_list': [[x for x in a_latin(pool.alias_en[i]).split(' ') if x] + ex_lat.get(i, '').split() for i in range(N)],
            'ex_core': ex_core}


FEATS = ['s_rule', 's_lat', 's_max', 'gap_rule', 'gap_lat', 'rank_rule', 'rank_lat', 'has_alias', 'near_place', 'has_place',
         'log_dupes', 'q_best_rule', 'q_best_lat', 'jw_kana', 'jw_hangul', 'jw_lat', 'ratio_kana', 'partial_kana', 'len_gap',
         'prefix', 'raw_sim', 'raw_gap', 'hanja_sim', 'hanja_gap', 'alias_jw', 'has_extra_alias']
BASE22 = list(range(22))


def build(df, idx, use_hanja=True):
    qs = df['query'].astype(str).tolist()
    S_rule = (vec.transform([core(q) for q in qs]) @ M_rule.T).toarray()
    S_lat = (idx['vl'].transform([q_latin(q) for q in qs]) @ idx['ML'].T).toarray()
    S_raw = (idx['vr'].transform([q.lower() for q in qs]) @ idx['MR'].T).toarray()
    hj = [hanja_read(q) for q in qs]
    S_hj = (hj_vec.transform(hj) @ M_hj.T).toarray() if use_hanja else np.zeros_like(S_rule)
    X, qid, y, cand = [], [], [], []
    for n, (_, r) in enumerate(df.iterrows()):
        a, b, c3, h = S_rule[n], S_lat[n], S_raw[n], S_hj[n]
        chans = [np.argsort(-a)[:K], np.argsort(-b)[:K], np.argsort(-c3)[:K]]
        if use_hanja and hj[n]:
            chans.append(np.argsort(-h)[:K])
        c = np.unique(np.concatenate(chans))
        pts = place_points(qs[n], r.get('region_hint', ''))
        d = dist_to(pts)
        near = np.exp(-d[c]) if d is not None else np.zeros(len(c))
        ra = (-a[c]).argsort().argsort(); rb = (-b[c]).argsort().argsort()
        qk, ql = core(qs[n]), q_latin(qs[n])
        f_ex = []
        for j in c:
            k = kana_key[j]
            lat = max([JaroWinkler.normalized_similarity(ql, x) for x in [lat_rule[j]] + idx['lat_list'][j] if x] or [0])
            al = max([JaroWinkler.normalized_similarity(qk, x) for x in idx['ex_core'].get(j, []) if x] or [0])
            f_ex.append([JaroWinkler.normalized_similarity(qk, k), JaroWinkler.normalized_similarity(qk, hangul_key[j]), lat,
                         fuzz.ratio(qk, k) / 100, fuzz.partial_ratio(qk, k) / 100, abs(len(qk) - len(k)) / max(len(qk), len(k), 1),
                         float(qk[:2] == k[:2]), c3[j], c3[j] - c3[c].max(), h[j], h[j] - h[c].max() if hj[n] else -1.0,
                         al, float(j in idx['ex_core'])])
        f = np.column_stack([a[c], b[c], np.maximum(a[c], b[c]), a[c] - a[c].max(), b[c] - b[c].max(), ra, rb,
                             idx['has_alias'][c], near, np.full(len(c), float(bool(pts))), np.log1p(dupes[c]),
                             np.full(len(c), a[c].max()), np.full(len(c), b[c].max()), np.array(f_ex)])
        g = ykiho_idx.get(r['gold_ykiho'], -1)
        X.append(f); qid += [n] * len(c); y += list(c == g); cand += list(c)
    return np.vstack(X), np.array(qid), np.array(y, int), np.array(cand)


def lgbm():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1)


def top1(score, qid, y, cand):
    df = pd.DataFrame({'q': qid, 's': score, 'y': y, 'c': cand}).sort_values(['q', 's'], ascending=[True, False])
    g = df.groupby('q', sort=True)
    f = g.head(1).set_index('q')
    rec = g.y.max()
    return f.s.values, f.y.values.astype(bool), f.c.values.astype(int), rec.values.astype(bool)


# ---------- 공개 목록 별칭 (강남구청·관광공사의 외국어 이름 ↔ 명단) ----------
real = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'clinic', 'public_aliases.csv'), dtype=str).fillna('')


def gy(r):
    if r.gold_name == 'NONE':
        return 'NONE'
    m = pool.index[(pool.name == r.gold_name) & (pool.sigungu == r.gold_sigungu)]
    return pool.ykiho[m[0]]


SOURCES = ['강남구청', '관광공사 JPN', '관광공사 ENG']  # v1.2.2: Creatrip(민간) 별칭 제외


def alias_from(srcs):
    ex = {}
    for _, r in real[real.src.isin(srcs) & (real.gold_ykiho != 'NONE')].iterrows():
        ex.setdefault(ykiho_idx[r.gold_ykiho], []).append(r['query'])
    return ex


# ---------- 5. 브랜드 확인 ----------
AREA = re.compile(r'^(강남|신사|압구정|청담|홍대|명동|서초|신촌|잠실|역삼|논현|신논현|도곡|양재|건대|종로|을지로|이대|여의도|목동|성수|삼성|선릉|대치|방배|교대|마포)\s*')
def brand_group(name):
    b = re.sub(r'\s', '', name)
    b = re.sub(r'(명동|강남|홍대|신촌|잠실|압구정|청담)?(점|본점)$', '', b)
    b = AREA.sub('', b)
    b = re.sub(r'(성형외과의원|피부과의원|성형외과|피부과|의원|클리닉)$', '', b)
    return b
BG = pool['name'].map(brand_group).values
BG_N = pd.Series(BG).map(pd.Series(BG).value_counts()).values


# 학습 코드는 빠졌습니다 (dev4·dev6가 이름만 가져다 씀)
syn = {}
