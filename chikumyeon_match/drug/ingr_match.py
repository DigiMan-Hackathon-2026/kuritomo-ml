"""일본 성분명(가타카나·한자) → 한국 허가 성분(영문 INN) 연결 + 성분 겹침 계산.

방법: 염·수화물 같은 꼬리말(塩酸塩=Hydrochloride, 水和物=Hydrate…)을 떼어 '본체'만 비교.
     본체는 가타카나를 로마자로 바꾸고, 영어 철자를 소리 나는 대로 고친 뒤(ph→f, c→k/s…) 글자 유사도로 가장 가까운 한국 성분을 고름.
     한자 이름(酸化マグネシウム 등)과 소리로 안 되는 것은 작은 사전으로 처리."""
import re, unicodedata, os
import pandas as pd
from rapidfuzz.distance import JaroWinkler
import pykakasi

_K = pykakasi.kakasi()
HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'drug')
POOL = os.path.join(_DATA, 'drug_pool.csv')

# 꼬리말(염·형태). 비교할 때는 떼고 본체만 본다.
SALT_EN = ['hydrochloride', 'hydrobromide', 'maleate', 'fumarate', 'phosphate', 'sulfate', 'acetate', 'besylate', 'mesylate',
           'tartrate', 'bitartrate', 'citrate', 'succinate', 'nitrate', 'bromide', 'iodide', 'chloride', 'hydrate', 'anhydrous',
           'monohydrate', 'dihydrate', 'trihydrate', 'sesquihydrate', 'sodium', 'potassium', 'calcium', 'magnesium', 'disodium',
           'dipotassium', 'micronized', 'with', 'colloidal', 'silica', 'ester', 'salt', 'free', 'base', 'powder', 'granule', 'dried', 'extract']
SALT_JA = [('臭化水素酸塩', ''), ('塩酸塩', ''), ('マレイン酸塩', ''), ('フマル酸塩', ''), ('リン酸塩', ''), ('硫酸塩', ''), ('酢酸エステル', ''),
           ('酒石酸塩', ''), ('クエン酸塩', ''), ('コハク酸塩', ''), ('硝酸塩', ''), ('水和物', ''), ('無水', ''), ('ナトリウム', ''), ('カリウム', ''),
           ('カルシウム', ''), ('塩化物', ''), ('二', '')]
# 소리로 못 잇는 것 (한자 이름·일본식 이름) — 일본 일반약 성분표에 자주 나오는 것만
JA_DICT = {'酸化マグネシウム': 'magnesium oxide', '酸化亜鉛': 'zinc oxide', 'トラネキサム酸': 'tranexamic acid', 'アスコルビン酸': 'ascorbic acid',
           'ウルソデオキシコール酸': 'ursodeoxycholic acid', 'ニコチン酸アミド': 'nicotinamide', 'パントテン酸カルシウム': 'calcium pantothenate',
           'カルボシステイン': 'carbocisteine', 'l-カルボシステイン': 'carbocisteine', 'アリルイソプロピルアセチル尿素': 'allylisopropylacetylurea',
           'ブロモバレリル尿素': 'bromovalerylurea', 'グリチルリチン酸二カリウム': 'dipotassium glycyrrhizinate', 'l-メントール': 'l-menthol',
           'dl-メントール': 'dl-menthol', 'メントール': 'menthol', 'カフェイン': 'caffeine', 'ヒドロコルチゾン酢酸エステル': 'hydrocortisone acetate',
           'ビタミンc': 'ascorbic acid', 'ビタミンb2': 'riboflavin', 'ビタミンb6': 'pyridoxine', 'ビタミンb1': 'thiamine', 'センノシド': 'sennoside',
           'アズレンスルホン酸ナトリウム': 'sodium gualenate', 'ロートエキス': 'scopolia extract', '乾燥水酸化アルミニウムゲル': 'dried aluminum hydroxide gel',
           '合成ヒドロタルサイト': 'hydrotalcite', '炭酸水素ナトリウム': 'sodium bicarbonate', '沈降炭酸カルシウム': 'precipitated calcium carbonate',
           '水酸化マグネシウム': 'magnesium hydroxide', 'サリチル酸メチル': 'methyl salicylate', 'ハッカ油': 'peppermint oil', 'カンフル': 'camphor',
           'dl-カンフル': 'dl-camphor', 'd-カンフル': 'd-camphor', 'ノニル酸ワニリルアミド': 'nonivamide', 'メチルメチオニンスルホニウムクロリド': 'methylmethionine sulfonium chloride',
           'アスピリン': 'aspirin', 'アセチルサリチル酸': 'aspirin', 'ビタミンe': 'tocopherol', 'チアミン塩化物塩酸塩': 'thiamine'}


GENERIC = {'oxide', 'hydroxide', 'carbonate', 'bicarbonate', 'silicate', 'acid', 'chloride', 'sulfate', 'phosphate', 'gluconate', 'citrate', 'lactate', 'aluminate'}
HYDR = {'hydrate', 'anhydrous', 'monohydrate', 'dihydrate', 'trihydrate', 'sesquihydrate', 'dried', 'precipitated', 'with'}


def en_base(s):
    s = unicodedata.normalize('NFKC', str(s)).lower()
    s = re.sub(r'\(.*?\)', ' ', s)
    allw = [x for x in re.split(r'[^a-z0-9\-]+', s) if x]
    w = [x for x in allw if x not in SALT_EN]
    if not w or set(w) <= GENERIC:   # 산화마그네슘·산화아연처럼 금속이 본체인 경우는 금속 이름을 남김
        w = [x for x in allw if x not in HYDR]
    return ' '.join(w).strip()


def sound_en(s):   # 영어 철자를 소리 나는 대로
    s = re.sub(r'[^a-z]', '', s.lower())
    for a, b in [('ph', 'f'), ('th', 't'), ('ck', 'k'), ('qu', 'kw'), ('x', 'ks'), ('y', 'i'), ('w', 'u')]:
        s = s.replace(a, b)
    s = re.sub(r'c(?=[eiy])', 's', s).replace('c', 'k')
    s = s.replace('h', '')
    return re.sub(r'(.)\1+', r'\1', s)


def skel(s):   # 자음 뼈대: 일본어가 끼워 넣는 모음 차이를 없앰
    s = s.replace('l', 'r').replace('v', 'b')
    return re.sub(r'(.)\1+', r'\1', re.sub(r'[aeiou]', '', s))


def sim(a, b):
    return 0.4 * JaroWinkler.normalized_similarity(a, b) + 0.6 * JaroWinkler.normalized_similarity(skel(a), skel(b))


def sound_ja(s):   # 가타카나 → 로마자 → 같은 규칙
    r = ''.join(x['hepburn'] for x in _K.convert(s))
    for a, b in [('shi', 'si'), ('chi', 'ti'), ('tsu', 'tu'), ('sh', 's'), ('ch', 't'), ('j', 'z'), ('fu', 'fu'), ('v', 'b')]:
        r = r.replace(a, b)
    return sound_en(r)


def ja_base(s):
    s = unicodedata.normalize('NFKC', str(s)).strip().lower()
    s = re.sub(r'^(dl|d|l)-', '', s)
    s = re.sub(r'[（(].*?[)）]', '', s)
    if s in JA_DICT:
        return ('dict', en_base(JA_DICT[s]))
    t = s
    for a, b in SALT_JA:
        t = t.replace(a, b)
    if t in JA_DICT:
        return ('dict', en_base(JA_DICT[t]))
    return ('sound', t)


class Vocab:
    def __init__(self, pool_path=POOL):
        d = pd.read_csv(pool_path, dtype=str).fillna('')
        self.pool = d
        names = sorted({x.strip() for v in d.ingr for x in v.split('/') if x.strip()})
        self.base = {}
        for n in names:
            b = en_base(n)
            if b:
                self.base.setdefault(b, []).append(n)
        self.keys = list(self.base)
        self.snd = {b: sound_en(re.sub(r'^(dl|d|l)-', '', b)) for b in self.keys}
        self.prod_bases = [frozenset(en_base(x) for x in v.split('/') if x.strip()) for v in d.ingr]

    def match_one(self, ja):
        how, b = ja_base(ja)
        if how == 'dict':
            if b in self.base:
                return {'ja': ja, 'base': b, 'how': 'dict', 'score': 1.0}
            q = sound_en(b)
        else:
            if re.search(r'[一-鿿]', b) and not re.search(r'[ァ-ヶ]', b):
                return {'ja': ja, 'base': None, 'how': 'kanji_unknown', 'score': 0.0}   # 생약(한자) 등: 사전 없으면 모름
            q = sound_ja(b)
        qs = {q, q.replace('zi', 'di'), q.replace('zu', 'du')}   # ジ·ヅ는 영어 di·du 소리도 됨
        best, bs = None, 0.0
        for k in self.keys:
            s = max(sim(x, self.snd[k]) for x in qs)
            if s > bs:
                best, bs = k, s
        ok = bs >= 0.84
        return {'ja': ja, 'base': best if ok else None, 'guess': best, 'how': how, 'score': round(bs, 3)}

    def match(self, ja_list):
        return [self.match_one(x) for x in ja_list]

    def overlap_products(self, bases, top=3, otc_only=True):
        """일본 약 성분(본체 집합)과 겹치는 한국 제품. 같은 조합 → 많이 겹침 → 일반약 → e약은요 있는 것 순."""
        B = frozenset(x for x in bases if x)
        if not B:
            return []
        d = self.pool
        rows = []
        for i, pb in enumerate(self.prod_bases):
            inter = B & pb
            if not inter:
                continue
            if otc_only and d.otc[i] != '일반의약품':
                continue
            rows.append((pb == B, len(inter), -len(pb - B), d.easy_available[i] == 'True', i, inter))
        rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]), reverse=True)
        out, seen = [], set()
        for same, n, extra, easy, i, inter in rows:
            br = d.brand_key[i] or d.name[i]
            if br in seen:
                continue
            seen.add(br)
            out.append({'name': d.name[i], 'item_seq': d.seq[i], 'otc': d.otc[i], 'same_combination': bool(same),
                        'overlap': sorted(inter), 'overlap_n': n, 'jp_n': len(B), 'kr_n': len(self.prod_bases[i])})
            if len(out) >= top:
                break
        return out


def compare(kr_ingr_en, ja_list, V):
    """흐름 A: 받은 한국 약(영문 성분)과 일본 약(일본 성분표)의 겹치는 성분."""
    kb = {en_base(x): x for x in kr_ingr_en.split('/') if x.strip()}
    m = V.match(ja_list)
    both = [(r['ja'], kb[r['base']]) for r in m if r['base'] in kb]
    unknown = [r['ja'] for r in m if not r['base']]
    return {'overlap': both, 'jp_unmatched': unknown, 'matches': m}
