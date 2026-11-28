"""약품명 매칭 모델용 데이터 생성 (병원 매칭과 같은 구조).

근거(보고서 「찍으면 안심」):
- 약 카드는 처방전이나 약 포장에서 읽은 약품명으로 식약처 자료를 찾는다 → 읽은 이름은 함량·제형·괄호 성분이 빠지거나 글자가 틀린다.
- "같은 브랜드도 제품마다 성분이 다르다"(パブロンゴールドA vs SゴールドW) → 같은 브랜드의 다른 제품을 어려운 오답으로 넣는다.
- 시술 뒤 약국에서 받는 약이 중심 → 항생제·진통소염제·항히스타민·피부 외용제를 더 많이 출제한다.
- 못 찾으면 "확인하지 못했습니다" → 명단에 없는 약(일본 약 등) 문제를 섞는다.

사용:
  python3 build_drug_data.py --pool mfds_permit.csv --out out/
"""
import argparse, json, random, re, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

SEED = 11
ALIASES = {
    'seq': ['ITEM_SEQ', 'itemSeq', '품목기준코드', 'PRDLST_STDR_CODE'],
    'name': ['ITEM_NAME', 'itemName', '품목명', '제품명'],
    'entp': ['ENTP_NAME', 'entpName', '업체명'],
    'otc': ['SPCLTY_PBLC', 'ETC_OTC_NAME', 'ETC_OTC_CODE', '전문일반', '전문일반구분'],
    'ingr': ['MAIN_ITEM_INGR', 'ITEM_INGR_NAME', 'MAIN_INGR_ENG', 'MATERIAL_NAME', '주성분', '주성분명'],
    'cancel': ['CANCEL_NAME', 'CANCEL_DATE', '취소상태', '취소일자'],
}
FORMS = ['서방정', '연질캡슐', '경질캡슐', '필름코팅정', '정', '캡슐', '시럽', '현탁액', '산', '과립', '연고', '크림', '겔', '로션', '패취', '플라스타', '액', '점안액']
FORM_RE = '|'.join(sorted(FORMS, key=len, reverse=True))
STRENGTH_RE = r'\s*\d+(?:\.\d+)?\s*(?:밀리그램|밀리그람|mg|㎎|마이크로그램|mcg|그램|g|밀리리터|mL|ml|%)(?:/\d*\s*\w+)?'
# 시술 뒤 받는 약 (피부·미용 시술 후 처방에서 흔한 성분)
AFTERCARE_EN = r'(?i)cefaclor|cefadroxil|amoxicillin|clarithromycin|roxithromycin|ibuprofen|acetaminophen|dexibuprofen|naproxen|cetirizine|fexofenadine|loratadine|epinastine|mupirocin|fusidic|gentamicin|betamethasone|hydrocortisone|triamcinolone|tranexamic|dexpanthenol|acyclovir|valacyclovir'
AFTERCARE = r'세파클러|세파드록실|아목시실린|클라리스로마이신|록시스로마이신|이부프로펜|아세트아미노펜|덱시부프로펜|나프록센|세티리진|레보세티리진|펙소페나딘|로라타딘|에피나스틴|무피로신|푸시드산|겐타마이신|베타메타손|히드로코르티손|트리암시놀론|트라넥삼산|덱스판테놀|아시클로버|발라시클로버'
OCR_CONFUSE = [('0', 'O'), ('1', 'l'), ('정', '청'), ('밀리그램', '밀리그람'), ('캡슐', '켑슐'), ('mg', 'mq'), ('5', 'S')]


def read_any(path):
    p = Path(path)
    if p.suffix.lower() in ('.xlsx', '.xls'):
        return pd.read_excel(p, dtype=str)
    for enc in ('utf-8-sig', 'cp949'):
        try:
            return pd.read_csv(p, dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue


def pick(df, key, required=False):
    for c in ALIASES[key]:
        if c in df.columns:
            return df[c].fillna('').astype(str).str.strip()
    if required:
        raise KeyError(f'{key} 열 없음. 있는 열: {list(df.columns)}')
    return pd.Series([''] * len(df), index=df.index)


def norm(s):
    s = unicodedata.normalize('NFKC', str(s)).lower()
    s = s.replace('밀리그람', 'mg').replace('밀리그램', 'mg')
    return re.sub(r'[\s\-_·.()（）\[\]]', '', s)


def strip_paren(s):
    """괄호 안에 괄호가 있는 이름(예: ...(아목시실린·클라불란산칼륨(2:1)))도 깨끗이 뗀다."""
    prev = None
    while prev != s:
        prev, s = s, re.sub(r'\([^()]*\)', '', s)
    return s.replace('(', '').replace(')', '').strip()


def parse(name):
    m = re.search(r'\((.*)\)\s*$', name) or re.search(r'\((.*)\)', name)
    paren = [m.group(1)] if m else []
    core = strip_paren(name)
    strength = ''.join(m.group(0) for m in re.finditer(STRENGTH_RE, core)).strip()
    no_str = re.sub(STRENGTH_RE, '', core).strip()
    form = (re.search(f'({FORM_RE})$', no_str) or re.search(f'({FORM_RE})', no_str))
    form = form.group(1) if form else ''
    brand = re.sub(f'({FORM_RE})$', '', no_str).strip() or no_str
    return brand, form, strength, ', '.join(paren)


def load_pool(path):
    raw = read_any(path)
    df = pd.DataFrame({k: pick(raw, k, k == 'name') for k in ALIASES})
    if (df.seq == '').all():
        df['seq'] = [f'row{i}' for i in range(len(df))]
    df = df[df.cancel.isin(['', '정상', 'nan'])].drop_duplicates('seq')
    df['name_official'] = df.name
    # 수출명·수출용 표기는 국내 처방전·포장에 없으므로 뗀다
    df['name'] = df.name.str.replace(r'\((?:수출명|수출용)[^)]*\)', '', regex=True).str.strip()
    # 약국에서 받는 약이 아닌 주사제·수액은 뺀다 (시술 뒤 약국 장면이 기준)
    inj = df.name.str.contains(r'주사|수액|주(?=\d|\(|$)|주\s*\d', regex=True)
    df = df[~inj]
    parts = df.name.map(parse)
    df['brand'] = parts.map(lambda x: x[0]); df['form'] = parts.map(lambda x: x[1])
    df['strength'] = parts.map(lambda x: x[2]); df['paren'] = parts.map(lambda x: x[3])
    df['brand_key'] = df.brand.map(norm)
    df['brand_products'] = df.groupby('brand_key').seq.transform('size')
    df['aftercare'] = (df.paren + ' ' + df.name).str.contains(AFTERCARE) | df.ingr.str.contains(AFTERCARE_EN)
    return df.reset_index(drop=True)


# ---- 처방전·포장에서 읽힌 듯한 변형 ----
def v_no_paren(rng, d, s): return strip_paren(s), '괄호 성분 빠짐'
def v_no_strength(rng, d, s): return re.sub(STRENGTH_RE, '', s).strip(), '함량 빠짐'
def v_unit(rng, d, s): return s.replace('밀리그램', 'mg').replace('밀리그람', 'mg') if '밀리그' in s else s.replace('mg', '밀리그램'), '단위 표기'
def v_no_form(rng, d, s): return re.sub(f'({FORM_RE})(?=\\s*\\d|$|\\()', '', s, count=1).strip(), '제형 빠짐'
def v_space(rng, d, s): return re.sub(r'(\d)', r' \1', s, count=1), '띄어쓰기'
def v_entp(rng, d, s): return (d['entp'].replace('(주)', '').replace('주식회사', '').strip() + ' ' + s) if d['entp'] else s, '업체명 붙음'
def v_ocr(rng, d, s):
    opts = [(a, b) for a, b in OCR_CONFUSE if a in s]
    if not opts:
        i = rng.randrange(len(s)) if len(s) > 3 else 0
        return (s[:i] + s[i + 1:] if len(s) > 3 else s), '읽기 오류'
    a, b = rng.choice(opts)
    return s.replace(a, b, 1), '읽기 오류'
def v_brand(rng, d, s): return d['brand'], '브랜드만'

VARIANTS = [v_no_paren, v_no_strength, v_unit, v_no_form, v_space, v_entp, v_ocr]


def make_query(rng, d):
    if rng.random() < 0.08:
        fs = [v_brand]
    else:
        fs = sorted(rng.sample(VARIANTS, rng.choice([1, 2, 2, 3])), key=VARIANTS.index)
    q, tags = d['name'], []
    for f in fs:
        q2, t = f(rng, d, q)
        q2 = re.sub(r'\s+', ' ', q2).strip()
        if q2 and q2 != q:
            q = q2; tags.append(t)
    if not tags:  # 고를 변형이 이름에 해당하지 않으면 읽기 오류라도 하나 넣는다
        q2, t = v_ocr(rng, d, q)
        if q2 != q:
            q, tags = q2, [t]
    ko_ingr = d['paren'].split(',')[0].strip()
    ingr_hint = ko_ingr if ko_ingr and rng.random() < 0.4 else ''  # 포장에 한국어 성분명이 보일 때
    return q, tags or ['원래 이름'], ingr_hint


JP_NOT_IN_KR = ['パブロンゴールドA', 'パブロンSゴールドW', 'イブクイック頭痛薬', 'キャベジンコーワα', 'バファリンA', 'ロイヒつぼ膏', '正露丸', '太田胃散']


def build(pool, n, none_rate, rng):
    w = np.where(pool.aftercare, 4.0, 1.0) * np.where(pool.otc.str.contains('일반'), 1.5, 1.0)
    idx = rng.choices(range(len(pool)), weights=w, k=n)
    rows = []
    for i in idx:
        d = pool.iloc[i]
        q, tags, ingr = make_query(rng, d)
        rows.append({'query': q, 'ingr_hint': ingr, 'gold_seq': d.seq, 'gold_name': d['name'], 'gold_entp': d.entp,
                     'transforms': '+'.join(tags), 'brand_products': int(d.brand_products), 'aftercare': bool(d.aftercare)})
    for _ in range(int(n * none_rate)):  # 한국 명단에 없는 약: 일본 약 이름, 없는 이름
        q = rng.choice(JP_NOT_IN_KR) if rng.random() < 0.5 else ''.join(rng.choice('가나다라마바사아자타파하린솔') for _ in range(3)) + rng.choice(['정', '캡슐', '연고'])
        rows.append({'query': q, 'ingr_hint': '', 'gold_seq': 'NONE', 'gold_name': '', 'gold_entp': '',
                     'transforms': '명단에 없음', 'brand_products': 0, 'aftercare': False})
    return pd.DataFrame(rows)


def split_by_brand(q, pool, rng):
    """같은 브랜드가 학습과 시험에 동시에 나오지 않게 브랜드 단위로 나눈다."""
    bkey = dict(zip(pool.seq, pool.brand_key))
    keys = sorted({bkey[s] for s in q.gold_seq if s != 'NONE'})
    rng.shuffle(keys)
    n = len(keys)
    part = {k: ('train' if j < 0.7 * n else 'val' if j < 0.85 * n else 'test') for j, k in enumerate(keys)}
    q['split'] = [part[bkey[s]] if s != 'NONE' else rng.choices(['train', 'val', 'test'], [0.7, 0.15, 0.15])[0] for s in q.gold_seq]
    return q


def candidates(pool, q, k=20):
    alias = pool.name.map(norm)
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 3), sublinear_tf=True, min_df=1).fit(alias)
    P = vec.transform(alias)
    pairs, hits = [], []
    seq_to_i = {s: i for i, s in enumerate(pool.seq)}
    bk = pool.brand_key.values
    for start in range(0, len(q), 2000):  # 명단이 커서 나눠서 계산
        chunk = q.iloc[start:start + 2000]
        S = (vec.transform(chunk['query'].map(norm)) @ P.T).toarray()
        top = np.argsort(-S, axis=1)[:, :k]
        for r, row in enumerate(chunk.itertuples()):
            cand = list(top[r])
            g = seq_to_i.get(row.gold_seq)
            hits.append(g is not None and g in cand)
            if row.split == 'train' and g is not None and g not in cand:
                cand[-1] = g
            if g is not None:  # 같은 브랜드의 다른 제품을 어려운 오답으로
                sib = [j for j in np.where(bk == bk[g])[0] if j != g and j not in cand][:3]
                for t, j in enumerate(sib):
                    cand[-2 - t] = j
            for rank, j in enumerate(cand):
                c = pool.iloc[j]
                pairs.append({'qid': row.qid, 'split': row.split, 'rank': rank, 'retrieval_score': round(float(S[r, j]), 4),
                              'cand_seq': c.seq, 'cand_name': c['name'], 'cand_entp': c.entp, 'cand_ingr': c.ingr[:200],
                              'cand_form': c.form, 'cand_strength': c.strength, 'cand_brand_products': int(c.brand_products),
                              'label': int(c.seq == row.gold_seq)})
    return pd.DataFrame(pairs), np.array(hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True)
    ap.add_argument('--easy', help='e약은요 CSV (약 카드용 효능·주의 여부 표시)')
    ap.add_argument('--out', default='out')
    ap.add_argument('--n', type=int, default=12000)
    ap.add_argument('--none-rate', type=float, default=0.1)
    a = ap.parse_args()
    rng = random.Random(SEED)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pool = load_pool(a.pool)
    if a.easy:
        e = read_any(a.easy)
        pool['easy_available'] = pool.seq.isin(set(e['itemSeq'].astype(str)))
    pool.to_csv(out / 'drug_pool.csv', index=False, encoding='utf-8-sig')
    q = build(pool, a.n, a.none_rate, rng)
    q = split_by_brand(q, pool, rng)
    q.insert(0, 'qid', [f'd{i:05d}' for i in range(len(q))])
    q.to_csv(out / 'drug_queries.csv', index=False, encoding='utf-8-sig')
    pairs, hits = candidates(pool, q)
    pairs.to_csv(out / 'drug_pairs.csv', index=False, encoding='utf-8-sig')
    top = pairs[pairs['rank'] == 0].set_index('qid').cand_seq
    g = q[(q.gold_seq != 'NONE') & (q.split == 'test')]
    ok = (top.reindex(g.qid).values == g.gold_seq.values)
    has = (q.gold_seq != 'NONE').values
    stats = {
        'pool_products': int(len(pool)), 'pool_otc': pool.otc.value_counts().head(4).to_dict(),
        'pool_aftercare': int(pool.aftercare.sum()), 'pool_easy_available': int(pool.get('easy_available', pd.Series(dtype=bool)).sum()), 'pool_brand_multi_products': int((pool.brand_products > 1).sum()),
        'queries': int(len(q)), 'queries_by_split': q.split.value_counts().to_dict(), 'queries_no_answer': int((~has).sum()),
        'transforms': q.transforms.str.split('+').explode().value_counts().to_dict(),
        'baseline_recall_at_20': {s: round(float(hits[has & (q.split == s).values].mean()), 3) for s in ['train', 'val', 'test']},
        'baseline_test_top1': round(float(ok.mean()), 3),
        'baseline_test_top1_brand_multi': round(float(ok[(g.brand_products > 1).values].mean()), 3),
        'pairs': int(len(pairs)), 'positive_pairs': int(pairs.label.sum()),
    }
    (out / 'stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
