"""병원 매칭 모델용 데이터 생성.

근거(보고서 「찍으면 안심」):
- 일본 환자의 약 70%가 피부과, 14%가 성형외과 → 명단을 서울의 피부과·성형외과 의원으로 좁힌다.
- 광고 속 클리닉명과 공식 기록의 매칭 정확도가 미확인 → 광고식 표기(일본어, 지점명, 줄임말, 오타)로 바꾼 문제를 만든다.
- 유치기관 파일에는 요양기호가 없어 이름·지역으로 맞춰야 함 → 이름+시군구로 붙이고, 애매한 경우를 따로 표시한다.
- "못 찾으면 확인하지 못했습니다를 정상 결과로" → 명단에 없는 병원 문제(정답 없음)를 섞는다.
- 동명 클리닉 오매칭 위험 → 같은 브랜드 다른 지역을 어려운 오답으로 넣는다.

사용:
  python3 build_match_data.py --pool 요양기관개설현황.csv [--foreign 유치기관현황.csv] --out out/
"""
import argparse, json, random, re, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from translit import to_katakana, to_roman

SEED = 7
ALIASES = {
    'ykiho': ['암호화된요양기호', '암호화요양기호', '암호화된 요양기호', '요양기호'],
    'name': ['요양기관명', '기관명'],
    'kind': ['종별코드명', '요양종별', '종별', '요양종별명'],
    'sido': ['시도코드명', '시도명', '시도'],
    'sigungu': ['시군구코드명', '시군구명', '시군구'],
    'addr': ['주소', '도로명주소', '소재지'],
    'dept': ['표시과목명', '표시과목', '진료과목명'],
    'opened': ['개설일자', '개설일'],
    'dong': ['읍면동', '읍면동명'],
}
# 일본 쪽에서 흔히 쓰는 지역 표기 (보고서 예시 광고가 강남구)
# 서울 25개 구의 일본어 광고 표기. 관광객이 동네 이름으로 부르는 곳은 그 이름(명동, 홍대, 성수, 이태원)
REGION_JA = {'강남구': '江南', '서초구': '瑞草', '중구': '明洞', '마포구': '弘大', '용산구': '梨泰院', '송파구': '蚕室',
             '종로구': '鍾路', '성동구': '聖水', '영등포구': '汝矣島', '강동구': '江東', '강북구': '江北', '강서구': '江西',
             '관악구': '冠岳', '광진구': '建大', '구로구': '九老', '금천구': '衿川', '노원구': '蘆原', '도봉구': '道峰',
             '동대문구': '東大門', '동작구': '銅雀', '서대문구': '新村', '성북구': '城北', '양천구': '木洞', '은평구': '恩平',
             '중랑구': '中浪'}
DONG_JA = {'신사동': '新沙', '압구정동': '狎鴎亭', '청담동': '清潭', '논현동': '論峴', '역삼동': '駅三', '명동': '明洞',
           '서교동': '弘大', '잠원동': '蚕院', '서초동': '瑞草'}
PROC = {  # 광고 시술명(일본어) → 기대 진료과
    '피부과': ['リフトアップ', 'ボトックス', 'ピコレーザー', '水光注射', 'ハイフ', 'ポテンツァ'],
    '성형외과': ['二重整形', '鼻整形', '脂肪吸引', '輪郭整形'],
}
SUFFIX = re.compile(r'(피부과의원|성형외과의원|피부과|성형외과|의원|클리닉)$')
FOCUS = ['강남구', '서초구']  # 문제의 절반 이상을 이 지역에서 (보고서 예시: 강남 리프팅 광고)
# 일반의 미용 클리닉이 몰린 곳: 강남·서초 + 홍대(마포)·명동(중구). 실제 일본어 여행 사이트에 홍대 클리닉이 나와서 넣음
GP_AREAS = ['강남구', '서초구', '마포구', '중구']


def read_any(path):
    p = Path(path)
    if p.suffix.lower() in ('.xlsx', '.xls'):
        return pd.read_excel(p, dtype=str)
    for enc in ('utf-8-sig', 'cp949', 'euc-kr'):
        try:
            return pd.read_csv(p, dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f'읽을 수 없는 인코딩: {path}')


def pick(df, key, required=True):
    for c in ALIASES[key]:
        if c in df.columns:
            return df[c].fillna('').str.strip()
    if required:
        raise KeyError(f'{key} 열을 찾지 못함. 있는 열: {list(df.columns)}')
    return pd.Series([''] * len(df), index=df.index)


SMALL = str.maketrans('ァィゥェォャュョッヮ', 'アイウエオヤユヨツワ')
GENERIC = re.compile(r'(美容整形外科|整形外科|美容外科|美容皮膚科|皮膚科|スキンクリニック|クリニック|医院|美容|グローバルセンター|'
                     r'피부과의원|성형외과의원|피부과|성형외과|의원|클리닉|clinic|skin|dermatology|plastic|surgery)')


def fold_kana(s):
    """일본어 표기 흔들림 줄이기: 탁점·반탁점 제거(デ→テ, ビ/ピ→ヒ), 작은 글자→큰 글자, 장음(ー) 제거."""
    s = s.replace('ジ', 'チ').replace('ヂ', 'チ').replace('ズ', 'ツ').replace('ヅ', 'ツ')  # 지/즈는 ジ·チ 둘 다로 적힘
    s = unicodedata.normalize('NFD', s)
    s = ''.join(ch for ch in s if ch not in '\u3099\u309a')
    return unicodedata.normalize('NFC', s).translate(SMALL).replace('ー', '')


def norm(s):
    s = unicodedata.normalize('NFKC', str(s)).lower()
    return re.sub(r'[\s\-_·.()（）;:]', '', fold_kana(s))


PLACE = re.compile(r'(江南|弘大|明洞|清潭|狎鴎亭|新沙|瑞草|蚕室|聖水|梨泰院|강남|홍대|명동|청담|압구정|신사|서초)(駅|역)?(店|院|점|역점)?|(店|院|점)$')


def core(s):
    """'클리닉, 皮膚科, 医院, 江南店' 같은 흔한 말을 떼고 이름의 고유한 부분만 남긴다
    (그리니피부과가 クリニック에 걸리는 문제). 지역은 이름이 아니라 따로 단서로 쓴다."""
    s = unicodedata.normalize('NFKC', str(s)).lower()
    s = GENERIC.sub('', s)
    s = PLACE.sub('', re.sub(r'\s+', ' ', s).strip())
    return norm(s)


def brand_of(name):
    b = name.replace(' ', '')
    for _ in range(2):
        b = SUFFIX.sub('', b)
    return b or name


def load_pool(path):
    raw = read_any(path)
    df = pd.DataFrame({k: pick(raw, k, k in ('name', 'sido', 'sigungu')) for k in ALIASES})
    if (df.ykiho == '').all():
        df['ykiho'] = [f'row{i}' for i in range(len(df))]
    # 한 기관이 표시과목마다 여러 줄일 수 있음 → 기관 단위로 묶기
    g = df.groupby('ykiho', as_index=False).agg({
        'name': 'first', 'kind': 'first', 'sido': 'first', 'sigungu': 'first', 'addr': 'first', 'opened': 'first',
        'dong': 'first', 'dept': lambda x: '|'.join(sorted({v for v in x if v}))})
    seoul = g[g.sido.str.contains('서울')]
    is_clinic = seoul.kind.str.contains('의원') & ~seoul.kind.str.contains('치과|한의') | (seoul.kind == '')
    is_beauty_dept = seoul.dept.str.contains('피부과|성형외과') | seoul.name.str.contains('피부|성형')
    # 강남·서초·마포·중구의 일반의 의원: 피부과 전문의가 아니어도 미용 시술을 하는 곳이 많고, 광고에도 자주 나온다
    is_gp_focus = seoul.dept.str.contains('일반의') & seoul.sigungu.isin(GP_AREAS)
    pool = seoul[is_clinic & (is_beauty_dept | is_gp_focus)].copy()
    pool['main_dept'] = np.select(
        [pool.name.str.contains('성형') | (pool.dept.str.contains('성형외과') & ~pool.dept.str.contains('피부과')),
         pool.dept.str.contains('피부과') | pool.name.str.contains('피부')],
        ['성형외과', '피부과'], default='일반의')
    pool['brand'] = pool.name.map(brand_of)
    if (pool.dong == '').all():
        pool['dong'] = pool.addr.str.extract(r'\(([^,)]*동)')[0].fillna('')
    pool['brand_dupes'] = pool.groupby(pool.brand.map(norm)).brand.transform('size')
    return pool.reset_index(drop=True)


def attach_foreign(pool, path):
    """유치기관 현황을 이름으로 붙인다. 이 파일은 지역이 시도(예: 서울)까지만 있고 요양기호가 없어서,
    서울 안에 같은 이름이 둘 이상이면 어느 곳인지 확정하지 않고 '확인필요'로 둔다."""
    raw = read_any(path)
    name_c = next((c for c in raw.columns if c in ('상호명', '유치기관명', '기관명')), None)
    if not name_c:
        raise KeyError(f'유치기관 파일에 기관명 열이 없음: {list(raw.columns)}')
    f = raw.copy()
    if '상태' in f: f = f[f['상태'].fillna('').str.contains('유지|정상')]
    if '기관구분' in f: f = f[~f['기관구분'].fillna('').str.contains('유치사업자')]  # 병원이 아닌 유치업체 제외
    if '지역' in f: f = f[f['지역'].fillna('').str.contains('서울')]
    fcount = f[name_c].map(norm).value_counts()
    pcount = pool.name.map(norm).value_counts()
    status, note = [], []
    for n in pool.name.map(norm):
        k = fcount.get(n, 0)
        if k == 0:
            status.append('미등록'); note.append('')
        elif k == 1 and pcount[n] == 1:
            status.append('등록'); note.append('서울 안에서 이름이 하나뿐')
        else:
            status.append('확인필요'); note.append(f'같은 이름: 유치기관 목록 {k}곳, 명단 {pcount[n]}곳')
    pool['foreign_reg'] = status
    pool['foreign_note'] = note
    return pool


# ---------- 광고식 표기 변형 (각각 근거 있는 유형) ----------
def t_space(rng, c, s):  # 띄어쓰기
    return re.sub(r'(피부과|성형외과|의원|클리닉)', r' \1', s).strip(), '띄어쓰기'

def t_drop_uiwon(rng, c, s):  # "의원" 생략
    return s.replace('의원', ''), '의원 생략'

def t_clinic(rng, c, s):  # 진료과 → 클리닉/스킨
    opts = ['클리닉', ' 클리닉', '스킨'] + ([' 피부클리닉'] if c['main_dept'] == '피부과' else [])
    return c['brand'] + rng.choice(opts), '클리닉 표기'

def t_branch(rng, c, s):  # 지점명
    place = c['dong'] or c['sigungu']
    if len(place) > 2 and place[-1] in '동구':
        place = place[:-1]  # 신사동 → 신사, 명동은 그대로
    return s + ' ' + rng.choice([place + '점', place + '역점', place]), '지점명'

def t_ja(rng, c, s):  # 일본어 광고 표기
    kana = to_katakana(c['brand'], voiced=rng.random() < 0.5, long=rng.random() < 0.3)
    tail = {'피부과': ['クリニック', '皮膚科', '美容皮膚科', 'スキンクリニック'], '성형외과': ['美容外科', '美容整形外科', 'クリニック'],
            '일반의': ['クリニック', '美容クリニック', '医院']}[c['main_dept']]
    region = DONG_JA.get(c['dong']) or REGION_JA.get(c['sigungu'], '')
    out = kana + rng.choice(tail)
    if region and rng.random() < 0.7:
        out = out + ' ' + region if rng.random() < 0.6 else region + 'の' + out
    return out, '일본어 표기'

def t_roman(rng, c, s):  # 영문 표기
    return to_roman(c['brand']) + rng.choice([' Clinic', ' Skin', ' Dermatology', ' clinic']), '영문 표기'

def t_typo(rng, c, s):  # 오타 (글자 하나 빠짐/중복)
    if len(s) < 4:
        return s, '오타'
    i = rng.randrange(1, len(s) - 1)
    return (s[:i] + s[i + 1:] if rng.random() < 0.5 else s[:i] + s[i] + s[i:]), '오타'

def t_short(rng, c, s):  # 브랜드만
    return c['brand'], '브랜드만'

KO_T = [t_short, t_clinic, t_drop_uiwon, t_space, t_branch, t_typo]


def make_query(rng, c):
    if rng.random() < 0.5:   # 일본 SNS 광고가 주 대상이라 절반은 일본어
        q, tags = t_ja(rng, c, c['name'])
        tags = [tags]
        if rng.random() < 0.15:
            q, t = t_typo(rng, c, q); tags.append(t)
    elif rng.random() < 0.15:
        q, t = t_roman(rng, c, c['name']); tags = [t]
    else:
        q, tags = c['name'], []
        if rng.random() < 0.1:  # 브랜드만 남기는 변형은 다른 변형을 지우므로 따로
            fs = [t_short] + ([t_typo] if rng.random() < 0.3 else [])
        else:
            fs = rng.sample(KO_T[1:], rng.choice([1, 1, 2, 2, 3]))
        fs.sort(key=KO_T.index)  # 이름을 통째로 바꾸는 변형이 먼저 오게
        for f in fs:
            q2, t = f(rng, c, q)
            q2 = re.sub(r'\s+', ' ', q2).strip()
            if q2 != q:  # 실제로 바뀐 경우에만 기록
                q = q2; tags.append(t)
    if not tags:
        tags = ['원래 이름']  # 이름이 짧아 변형해도 그대로인 경우
    proc = rng.choice(PROC.get(c['main_dept'], PROC['피부과']))
    region_hint = REGION_JA.get(c['sigungu'], '') if rng.random() < 0.6 else ''
    return q, tags, proc, region_hint


def fake_brand(rng, existing):
    syl = list('가나다라마바사아자차카타파하리비시지미니루수유애엘온린빈솔')
    while True:
        b = ''.join(rng.choice(syl) for _ in range(rng.choice([2, 3, 3, 4])))
        if norm(b) not in existing:
            return b


def build(pool, n_per_clinic, none_rate, rng):
    rows = []
    focus = pool.sigungu.isin(FOCUS)
    weights = np.where(focus, 3.0, 1.0)
    for idx, c in pool.iterrows():
        k = max(1, int(round(n_per_clinic * weights[idx] / weights.mean())))
        for _ in range(k):
            q, tags, proc, region = make_query(rng, c)
            rows.append({'query': q, 'region_hint': region, 'procedure': proc, 'expected_dept': c['main_dept'],
                         'gold_ykiho': c['ykiho'], 'gold_name': c['name'], 'gold_sigungu': c['sigungu'],
                         'transforms': '+'.join(tags), 'brand_dupes': c['brand_dupes']})
    existing = set(pool.brand.map(norm))
    n_none = int(len(rows) * none_rate)
    for i in range(n_none):  # 명단에 없는 병원 → 정답 없음
        b = fake_brand(rng, existing)
        dept = rng.choice(['피부과', '피부과', '성형외과'])
        sg = rng.choice(FOCUS + ['마포구', '중구'])
        fake = {'brand': b, 'name': b + dept + '의원', 'main_dept': dept, 'sigungu': sg, 'dong': ''}
        q, tags, proc, region = make_query(rng, fake)
        rows.append({'query': q, 'region_hint': region, 'procedure': proc, 'expected_dept': dept,
                     'gold_ykiho': 'NONE', 'gold_name': '', 'gold_sigungu': sg,
                     'transforms': '+'.join(tags + ['명단에 없음']), 'brand_dupes': 0})
    return pd.DataFrame(rows)


def split_by_clinic(q, rng):
    """같은 병원이 학습과 시험에 동시에 나오지 않게 병원 단위로 나눈다."""
    ids = sorted(set(q.gold_ykiho) - {'NONE'})
    rng.shuffle(ids)
    n = len(ids)
    part = {i: ('train' if j < 0.7 * n else 'val' if j < 0.85 * n else 'test') for j, i in enumerate(ids)}
    none_idx = q.index[q.gold_ykiho == 'NONE'].tolist()
    rng.shuffle(none_idx)
    m = len(none_idx)
    none_part = {i: ('train' if j < 0.7 * m else 'val' if j < 0.85 * m else 'test') for j, i in enumerate(none_idx)}
    q['split'] = [none_part[i] if g == 'NONE' else part[g] for i, g in zip(q.index, q.gold_ykiho)]
    return q


def candidates(pool, q, k=20):
    """후보 20개 뽑기의 기준선: 이름 + 가타카나 + 로마자를 글자 조각으로 비교."""
    alias = (pool.brand + ' ' + pool.brand.map(to_katakana) + ' ' + pool.brand.map(to_roman)).map(core)
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 3), sublinear_tf=True).fit(alias)
    P = vec.transform(alias)
    Q = vec.transform(q['query'].map(core))
    S = (Q @ P.T).toarray()
    top = np.argsort(-S, axis=1)[:, :k]
    pairs, hits = [], []
    brand_key = pool.brand.map(norm).values
    for qi, row in enumerate(q.itertuples()):
        cand = list(top[qi])
        gold = pool.index[pool.ykiho == row.gold_ykiho].tolist()
        hit = bool(gold) and gold[0] in cand
        hits.append(hit)
        if row.split == 'train' and gold and not hit:
            cand[-1] = gold[0]  # 학습 때는 정답을 후보에 넣어 랭커가 배우게 함
        # 어려운 오답: 같은 브랜드의 다른 지역 병원
        if gold:
            for j in np.where(brand_key == brand_key[gold[0]])[0]:
                if j != gold[0] and j not in cand:
                    cand[-2] = j
                    break
        for rank, j in enumerate(cand):
            c = pool.iloc[j]
            pairs.append({'qid': row.qid, 'split': row.split, 'rank': rank, 'retrieval_score': round(float(S[qi, j]), 4),
                          'cand_ykiho': c.ykiho, 'cand_name': c['name'], 'cand_sigungu': c.sigungu,
                          'cand_dept': c.dept, 'cand_main_dept': c.main_dept, 'cand_brand_dupes': int(c.brand_dupes),
                          'cand_foreign_reg': c.get('foreign_reg', ''),
                          'label': int(c.ykiho == row.gold_ykiho)})
    return pd.DataFrame(pairs), np.array(hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True)
    ap.add_argument('--foreign')
    ap.add_argument('--out', default='out')
    ap.add_argument('--per-clinic', type=float, default=4)
    ap.add_argument('--none-rate', type=float, default=0.1)
    a = ap.parse_args()
    rng = random.Random(SEED)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    pool = load_pool(a.pool)
    if a.foreign:
        pool = attach_foreign(pool, a.foreign)
    pool.to_csv(out / 'clinic_pool.csv', index=False, encoding='utf-8-sig')

    q = build(pool, a.per_clinic, a.none_rate, rng)
    q = split_by_clinic(q, rng)
    q.insert(0, 'qid', [f'q{i:05d}' for i in range(len(q))])
    q.to_csv(out / 'match_queries.csv', index=False, encoding='utf-8-sig')

    pairs, hits = candidates(pool, q)
    pairs.to_csv(out / 'match_pairs.csv', index=False, encoding='utf-8-sig')

    has_gold = (q.gold_ykiho != 'NONE').values
    stats = {
        'pool_clinics': int(len(pool)),
        'pool_by_dept': pool.main_dept.value_counts().to_dict(),
        'pool_focus_region': int(pool.sigungu.isin(FOCUS).sum()),
        'pool_same_brand_multi': int((pool.brand_dupes > 1).sum()),
        'foreign_reg': pool['foreign_reg'].value_counts().to_dict() if 'foreign_reg' in pool else '파일 없음',
        'queries': int(len(q)), 'queries_by_split': q.split.value_counts().to_dict(),
        'queries_no_answer': int((~has_gold).sum()),
        'transforms': q.transforms.str.split('+').explode().value_counts().to_dict(),
        'baseline_recall_at_20': {s: round(float(hits[has_gold & (q.split == s).values].mean()), 3) for s in ['train', 'val', 'test']},
        'pairs': int(len(pairs)), 'positive_pairs': int(pairs.label.sum()),
    }
    (out / 'stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
