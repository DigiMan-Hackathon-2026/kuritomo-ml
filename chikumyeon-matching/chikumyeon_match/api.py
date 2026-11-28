"""찍으면 안심 · 매칭 모델 사용 창구.

    from chikumyeon_match import match_clinic, match_drug
    match_clinic("ホンデid医院")
    match_drug("베아제정")                         # 약 이름(앞면)
    match_drug("베아제정", back="판크레아틴 ...")   # 상자 뒷면 성분까지 있으면 함께

모델 파일은 안전한 형식(LightGBM 텍스트, CatBoost .cbm, 보정값 JSON)이라 pickle을 열지 않습니다.
처음 부를 때 명단과 색인을 만드느라 시간이 걸리고(warmup), 그다음부터는 한 건에 1초 안쪽입니다.
"""
from __future__ import annotations
import os, re, sys, json, threading
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_lock = threading.Lock()

CARD_CODE = {'확인': 'confirm', '브랜드 확인': 'brand_confirm', '후보': 'candidates', '되묻기': 'ask'}


def _iso(cal, x):
    """Isotonic 보정 (sklearn IsotonicRegression(out_of_bounds='clip')과 같은 값)."""
    return np.interp(np.asarray(x, float), cal['x'], cal['y'])


# =====================================================================
# 병원 매칭 (모델 A, dev6)
# =====================================================================
class _Clinic:
    def __init__(self):
        sys.path.insert(0, os.path.join(_HERE, 'clinic'))
        import lightgbm as lgb
        import dev3, dev4, dev6, branch_cue
        from query_clean import clean_query_aug
        from scope_rule import OUT_OF_SCOPE
        self.dev3, self.dev4, self.branch_cue = dev3, dev4, branch_cue
        self.clean, self.oos_re = clean_query_aug, OUT_OF_SCOPE
        self.pool = dev3.pool
        md = os.path.join(_HERE, 'models', 'clinic')
        self.booster = lgb.Booster(model_file=os.path.join(md, 'lightgbm.txt'))
        self.cal = json.load(open(os.path.join(md, 'calibration.json')))
        self.card = json.load(open(os.path.join(md, 'card.json')))
        self.idx = dev6.index_with_lw(dev3.SOURCES)

    def _row(self, j, score=None):
        p = self.pool
        r = {'name': p.name[j], 'ykiho': p.ykiho[j], 'address': p.addr[j], 'sigungu': p.sigungu[j],
             'departments': p.dept[j], 'opened': p.opened[j], 'foreign_patient_registered': p.foreign_reg[j],
             'phone': p.phone[j], 'homepage': p.homepage[j]}
        if score is not None:
            r['score'] = round(float(score), 4)
        return r

    def run(self, texts, area_hints=None, top_k=20):
        d3 = self.dev3
        raw_q = pd.Series([str(t) for t in texts])
        df = pd.DataFrame({'query': raw_q.map(self.clean), 'region_hint': area_hints or [''] * len(raw_q),
                           'gold_ykiho': 'NONE'})
        X, q, y, c = self.dev4.build4(df, self.idx, True)
        raw = self.booster.predict(X)
        s1, _, pick, _ = d3.top1(raw, q, y, c)
        pick, _, nob = self.branch_cue.apply(list(raw_q), pick, q, c, raw, self.pool, d3.BG, d3.BG_N)
        pick, nm = self.branch_cue.apply_numbers(list(raw_q), pick, q, c, raw, self.pool)
        nob = nob | nm      # 숫자·지점 단서로 바꾼 건은 확정하지 않음
        p = _iso(self.cal['isotonic'], s1); pb = _iso(self.cal['isotonic_brand'], s1)
        oos = np.array([bool(self.oos_re.search(x)) for x in raw_q])
        core_l = [re.sub(r'(?i)clinic|医院|クリニック|美容外科|皮膚科|整形外科|[^A-Za-z]', '', x) for x in df['query']]
        short = np.array([0 < len(x) <= 2 and not re.search(r'[ぁ-んァ-ヶ一-鿿가-힣]{2}', re.sub(r'医院|クリニック|美容外科|皮膚科|整形外科', '', q0))
                          for x, q0 in zip(core_l, df['query'])])
        conf = (p >= self.card['threshold_confirm']) & ~oos & ~nob & ~short
        multi = d3.BG_N[pick] > 1
        bconf = ~conf & ~oos & multi & ((pb >= self.card['threshold_brand_confirm']) | (nob & (pb >= 0.5)))
        cards = np.where(conf, '확인', np.where(bconf, '브랜드 확인', np.where(p >= 0.5, '후보', '되묻기')))
        out = []
        for n in range(len(raw_q)):
            m = q == n
            order = np.argsort(-raw[m])
            cands = [int(j) for j in c[m][order]]
            cands = [int(pick[n])] + [j for j in cands if j != pick[n]]
            sc = dict(zip(c[m], raw[m]))
            res = {'query': raw_q[n], 'used_query': df['query'][n], 'card': str(cards[n]), 'card_code': CARD_CODE[str(cards[n])],
                   'prob': round(float(p[n]), 4), 'top1': self._row(int(pick[n]), sc.get(pick[n])),
                   'candidates': [self._row(j, sc.get(j)) for j in cands[:top_k]],
                   'blocked': {'out_of_scope': bool(oos[n]), 'short_acronym': bool(short[n]), 'branch_unclear': bool(nob[n])}}
            if cards[n] == '브랜드 확인':
                g = d3.BG[pick[n]]
                res['branches'] = [self._row(int(j)) for j in np.where(d3.BG == g)[0]]
            out.append(res)
        return out


# =====================================================================
# 약 매칭 (모델 B2)
# =====================================================================
class _Drug:
    def __init__(self):
        sys.path.insert(0, os.path.join(_HERE, 'drug'))
        from catboost import CatBoostClassifier
        import ranker_b2
        self.rb2 = ranker_b2
        self.pool = ranker_b2.pool
        md = os.path.join(_HERE, 'models', 'drug')
        self.model = CatBoostClassifier(); self.model.load_model(os.path.join(md, 'catboost.cbm'))
        self.conf = json.load(open(os.path.join(md, 'confidence.json')))
        self.cal = json.load(open(os.path.join(md, 'calibration.json')))['isotonic']
        self.card = json.load(open(os.path.join(md, 'card.json')))
        e = pd.read_csv(os.path.join(_HERE, 'data', 'drug', 'edi_index.csv'), dtype=str)
        e = e[e.unique.str.lower() == 'true']
        self.edi = dict(zip(e.code, e.seq))

    def _row(self, j, score=None):
        p = self.pool
        r = {'name': p.name[j], 'item_seq': p.seq[j], 'company': p.entp[j], 'ingredients': p.ingr[j],
             'type': p.otc[j], 'form': p.form[j], 'strength': p.strength[j]}
        if score is not None:
            r['score'] = round(float(score), 4)
        return r

    def _prob(self, pq):
        """확신 모델(표준화 + 로지스틱 회귀) → Isotonic 보정."""
        Xc = pq[self.conf['inputs']].values.astype(float)
        z = (Xc - np.array(self.conf['mean'])) / np.array(self.conf['scale'])
        logit = z @ np.array(self.conf['coef']) + self.conf['intercept']
        return _iso(self.cal, 1 / (1 + np.exp(-logit)))

    def _run(self, x):
        X, qid, y, cand = self.rb2.build2(x)
        s = self.model.predict_proba(X)[:, 1]
        pq = self.rb2.per_query(X, qid, y, s, len(x))
        return qid, cand, s, pq, self._prob(pq)

    def run(self, fronts, backs=None, top_k=20):
        fronts = [str(f) for f in fronts]
        backs = [str(b or '') for b in (backs or [''] * len(fronts))]
        x = pd.DataFrame({'query': fronts, 'ingr_hint': backs, 'gold_seq': 'NONE'})
        qid, cand, s, pq, p = self._run(x)
        use2 = np.zeros(len(x), bool)
        if any(backs):   # 앞+뒤를 합친 글로도 찾아서 확신이 높은 쪽을 씀 (뒷면에 이름이 있는 경우)
            full = [f if not b else f'{f} / 뒷면: {b}' for f, b in zip(fronts, backs)]
            qid2, cand2, s2, pq2, p2 = self._run(x.assign(query=full, ingr_hint=''))
            use2 = (p2 > p) & np.array([bool(b) for b in backs])
        out = []
        for n in range(len(x)):
            Q, C, S, PQ, P = (qid2, cand2, s2, pq2, p2) if use2[n] else (qid, cand, s, pq, p)
            m = Q == n
            order = np.argsort(-S[m]); cands = [int(j) for j in C[m][order]]
            top = int(C[PQ.pick[n]])
            cands = [top] + [j for j in cands if j != top]
            sc = dict(zip(C[m], S[m]))
            prob = float(P[n])
            card = '확인' if prob >= self.card['threshold_confirm'] else ('후보' if prob >= self.card['threshold_candidates'] else '되묻기')
            res = {'query': fronts[n], 'back': backs[n], 'card': card, 'card_code': CARD_CODE[card], 'prob': round(prob, 4),
                   'source': 'model', 'top1': self._row(top, sc.get(top)), 'candidates': [self._row(j, sc.get(j)) for j in cands[:top_k]]}
            # 보험코드(9자리)가 보이고 그 코드가 제품 하나만 가리키면 이름보다 코드를 믿음
            codes = re.findall(r'(?<![A-Z0-9])[A-Z0-9]{9}(?![A-Z0-9])', (fronts[n] + ' ' + backs[n]).upper())
            hit = next((self.edi[c] for c in codes if c in self.edi), None)
            if hit is not None and hit in self.rb2.seq_i:
                j = int(self.rb2.seq_i[hit])
                res.update({'card': '확인', 'card_code': 'confirm', 'prob': 1.0, 'source': 'insurance_code', 'top1': self._row(j)})
            out.append(res)
        return out


_C = _D = None


def _clinic():
    global _C
    with _lock:
        if _C is None:
            _C = _Clinic()
    return _C


def _drug():
    global _D
    with _lock:
        if _D is None:
            _D = _Drug()
    return _D


def match_clinic(text, area_hint: str = '', top_k: int = 20):
    """광고·간판에서 읽은 병원 이름(일본어·영어·한국어) → 심평원 명단의 병원.
    text: 문자열 하나 또는 문자열 리스트. 결과 dict(리스트면 dict 리스트)."""
    many = isinstance(text, (list, tuple))
    texts = list(text) if many else [text]
    hints = [area_hint] * len(texts) if isinstance(area_hint, str) else list(area_hint)
    r = _clinic().run(texts, hints, top_k)
    return r if many else r[0]


def match_drug(front, back=None, top_k: int = 20):
    """약 상자·약봉투에서 읽은 약 이름(한국어·일본어 표기) → 식약처 허가 제품.
    front: 앞면(이름) 글자, back: 뒷면·옆면 글자(성분 등, 없으면 None). 리스트도 됩니다."""
    many = isinstance(front, (list, tuple))
    fronts = list(front) if many else [front]
    backs = (list(back) if isinstance(back, (list, tuple)) else [back] * len(fronts))
    r = _drug().run(fronts, backs, top_k)
    return r if many else r[0]


def warmup():
    """서버 시작 때 한 번 불러 두면 첫 요청이 느리지 않습니다."""
    _clinic(); _drug()
