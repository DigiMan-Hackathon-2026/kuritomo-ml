"""약 매칭 결과(item_seq)에 카드용 정보를 붙임.
- 일반의약품: 식약처 e약은요 (효능·사용법·주의사항·상호작용·부작용·보관법)
- 전문의약품: 식약처 허가 상세정보(mfds_detail.csv, 받으면 연결) 효능효과만 짧게 + "약사 복약 안내를 따르세요"
- 일본어: 번역하지 않고, 원문에 있는 주의 유형을 찾아 미리 정해 둔 고정 문구를 붙임 (원어민 검수 전 초안)"""
import os, re, html
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'drug')
SRC_DATE = {'easy': '2026-11-26', 'permit': '2026-11-26', 'detail': '2026-11-28'}

# 고정 문구 (순서 = 보여 주는 우선순위, 최대 4개 + 마지막 공통 문구)
JA = {
 'drowsy':   ('졸음·운전', r'졸음|운전', '眠くなることがあります。服用後は車の運転や機械の操作をしないでください。'),
 'alcohol':  ('음주', r'음주|술을|알코올|매일 세 잔', '服用中はお酒を控えてください。'),
 'pregnant': ('임부', r'임부|임신', '妊娠中または妊娠している可能性がある方は、服用前に医師・薬剤師に相談してください。'),
 'nursing':  ('수유부', r'수유', '授乳中の方は、服用前に医師・薬剤師に相談してください。'),
 'otherdrug':('다른 약', r'다른 (?:약|의약품)|함께 (?:복용|사용)|병용', '他の薬（市販薬を含む）と一緒に使う場合は、薬剤師に相談してください。'),
 'organ':    ('간·신장', r'간장애|간질환|신장', '肝臓・腎臓の病気がある方は、服用前に医師・薬剤師に相談してください。'),
 'longterm': ('장기 사용', r'장기간|오랫동안|장기 ', '長く続けて使わず、症状が続く場合は医師に相談してください。'),
}
JA_ALWAYS = 'アレルギーや持病がある方、症状が良くならない場合は、薬剤師・医師に相談してください。'
JA_RX = '処方薬です。注意事項は薬剤師さんの服薬説明に従ってください。'
AGE_RE = re.compile(r'(?:만\s*)?(\d+)\s*(세|개월)\s*미만[^.。\n]{0,40}?(?:복용|사용|투여)하지\s*마')


def clean(s):
    s = '' if s is None or str(s) == 'nan' else str(s)
    s = html.unescape(re.sub(r'<[^>]+>', ' ', s))
    return re.sub(r'\s+', ' ', s).strip()


def short(s, n=90):
    s = clean(s)
    m = re.match(r'(.+?[.。])\s', s + ' ')
    s = m.group(1) if m and len(m.group(1)) <= n else s
    return s if len(s) <= n else s[:n].rstrip() + '…'


def short_rx(s, n=70):
    """전문의약품 효능효과 원문(의사·약사용)을 카드용으로 줄임: 균 목록은 빼고 적응증만, 번호·기호 떼고 앞 항목 2~3개."""
    s = clean(s)
    if '적응증' in s:
        s = s.split('적응증', 1)[1]
    s = re.sub(r'유효균종.*?(?=$)', '', s) if '적응증' not in s and '유효균종' in s else s
    items = [x.strip(' :ㆍ·,.') for x in re.split(r'\s*(?:[○•⦁·▪■□◦-]|\d+\)|\d+\.(?!\d)|[가-하]\.)\s+', ' ' + s) if x.strip(' :ㆍ·,.')]
    items = [x for x in items if len(x) >= 2]
    out = ''
    for x in items:
        nxt = (out + ', ' + x) if out else x
        if len(nxt) > n and out:
            break
        out = nxt
    if not out:
        out = s
    return out if len(out) <= n + 20 else out[:n].rstrip() + '…'


def ja_notes(text, side_effects=''):
    t = clean(text); se = clean(side_effects)
    out = []
    for k, (ko, pat, ja) in JA.items():
        if re.search(pat, t) or (k == 'drowsy' and re.search(pat, se)):   # 졸음은 부작용 칸에 적힌 경우가 많음
            out.append({'key': k, 'ko': ko, 'ja': ja})
    m = AGE_RE.search(t)
    if m:
        n, u = m.group(1), m.group(2)
        ja = f'{n}歳未満のお子様は使用しないでください。' if u == '세' else f'生後{n}か月未満の乳児には使用しないでください。'
        out.insert(0, {'key': 'age', 'ko': f'{n}{u} 미만 금지', 'ja': ja, 'evidence': m.group(0)})
    return out[:4]


class DrugInfo:
    def __init__(self):
        self.pool = pd.read_csv(os.path.join(_DATA, 'drug_pool.csv'), dtype=str).fillna('').set_index('seq', drop=False)
        e = pd.read_csv(os.path.join(_DATA, 'easy_info.csv'), dtype=str).fillna('')
        self.easy = e.drop_duplicates('itemSeq').set_index('itemSeq')
        p = os.path.join(_DATA, 'rx_efficacy.csv')   # 허가 상세정보에서 효능효과만 뽑은 것 (mfds_detail.csv 1.7GB → 정리본)
        self.detail = pd.read_csv(p, dtype=str).fillna('').drop_duplicates('ITEM_SEQ').set_index('ITEM_SEQ') if os.path.exists(p) else None

    def get(self, seq):
        seq = str(seq)
        if seq not in self.pool.index:
            return None
        r = self.pool.loc[seq]
        out = {'item_seq': seq, 'name': r['name'], 'company': r['entp'], 'type': r['otc'], 'ingredients_en': r['ingr'].split('/') if r['ingr'] else [],
               'efficacy': None, 'usage': None, 'cautions_ko': None, 'interactions_ko': None, 'side_effects_ko': None, 'storage_ko': None,
               'notes_ja': [], 'note_ja_last': JA_ALWAYS, 'source': None, 'source_date': None}
        if seq in self.easy.index:
            x = self.easy.loc[seq]
            out.update(efficacy=clean(x.efcyQesitm), usage=clean(x.useMethodQesitm),
                       cautions_ko=clean(' '.join([x.atpnWarnQesitm, x.atpnQesitm])), interactions_ko=clean(x.intrcQesitm),
                       side_effects_ko=clean(x.seQesitm), storage_ko=clean(x.depositMethodQesitm),
                       source='식품의약품안전처 의약품개요정보(e약은요)', source_date=SRC_DATE['easy'])
            out['notes_ja'] = ja_notes(' '.join([x.atpnWarnQesitm, x.atpnQesitm, x.intrcQesitm]), x.seQesitm)
        elif self.detail is not None and seq in self.detail.index:
            x = self.detail.loc[seq]
            out.update(efficacy=short_rx(x['EE_TEXT']), efficacy_full=x['EE_TEXT'], source='식품의약품안전처 의약품 제품 허가 상세정보(효능효과)', source_date=SRC_DATE['detail'])
        if r['otc'] == '전문의약품':
            out['notes_ja'] = []
            out['note_ja_last'] = JA_RX
        out['has_info'] = bool(out['efficacy'])
        return out


if __name__ == '__main__':
    D = DrugInfo()
    for s in ['202106092']:
        pass
    import json
    pool = D.pool
    for q in ['타이레놀정500밀리그람', '판피린', '지르텍', '판토록정20', '세파클러', '활명수']:
        m = pool[pool.name.str.contains(q)].head(1)
        if len(m):
            i = D.get(m.seq.iloc[0])
            print('==', i['name'], i['type'], '| 정보', i['has_info'], '|', (i['efficacy'] or '')[:70])
            for n in i['notes_ja']: print('    ', n['ko'], '→', n['ja'])
            print('    ', i['note_ja_last'])
