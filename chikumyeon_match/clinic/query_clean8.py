"""dev8 질의 쪽 읽기 보강 (dev7 위에)
1) 영어 낱말을 가타카나 소리로 덧붙임: AND→アンド, The wellness→ザウェルネス (alkana 사전 + 작은 보충 사전)
   대문자 약자(AND)는 알파벳 읽기(에이엔디)도 그대로 둠 → 둘 중 맞는 쪽을 모델이 고름
2) 사전에 없는 소문자 2~4글자(dod, bls)는 약자로 보고 알파벳 이름으로 읽음"""
import re, unicodedata
import alkana
import query_clean as Q
from query_clean7 import _acro7

EN = {'wellness': 'ウェルネス', 'aesthetic': 'エステティック', 'derma': 'ダーマ', 'plastic': 'プラスティック',
      'surgery': 'サージェリー', 'dental': 'デンタル', 'hair': 'ヘア', 'face': 'フェイス', 'body': 'ボディ',
      'forever': 'フォーエバー', 'ever': 'エバー', 'shine': 'シャイン', 'pure': 'ピュア', 'mint': 'ミント'}
# 병원 이름에 흔히 붙는 일반 영어 낱말: 소리로 바꿔 붙이면 이름과 상관없는 글자가 늘어 점수가 떨어짐 (v1.2 PLADEN PLASTIC SURGERY 회귀)
SKIP = {'clinic', 'clinics', 'hospital', 'medical', 'center', 'centre', 'plastic', 'surgery', 'dermatology', 'dermatologic', 'skin', 'beauty',
        'aesthetic', 'aesthetics', 'cosmetic', 'dental', 'laser', 'care', 'the', 'and', 'of', 'gangnam', 'seoul', 'myeongdong', 'hongdae', 'sinsa',
        'apgujeong', 'cheongdam', 'korea', 'branch', 'dr', 'st', 'myeong', 'dong', 'gu', 'ro', 'gil', 'station', 'store'}


def en_kana(w):
    lw = w.lower()
    if lw in SKIP - {'and', 'the'} or (len(lw) < 4 and lw not in ('and', 'the')):
        return None
    return EN.get(lw) or alkana.get_kana(lw)


def _word(t):   # 3글자 이상 영어 낱말(사전에 있음)은 알파벳 이름으로 읽지 않음 (SKIN→에스케이아이엔 방지). AND는 アンド로 읽힘
    return len(t) >= 3 and (t.lower() in SKIP or bool(alkana.get_kana(t.lower())))


def _lower_acro(t):
    return bool(re.fullmatch(r'[a-z]{2,4}', t)) and t not in Q.STOP_EN and t not in SKIP and not en_kana(t)


def aug8(c):
    s = re.sub(r"['’]s\b", '', unicodedata.normalize('NFKC', str(c)))
    toks = re.findall(r'[A-Za-z]+|[一-鿿]+', s)
    words = re.findall(r'[A-Za-z]+', s)
    kana = [k for k in (en_kana(w) for w in words) if k]
    kana_s = ''.join(kana) if len(kana) >= 1 else ''
    letters = []
    for t in toks:
        if (_acro7(t) and not _word(t)) or _lower_acro(t):
            letters.append(''.join(Q.KO_LETTER[ch] for ch in t.upper()))
        elif re.fullmatch(r'[一-鿿]+', t) and not re.search(r'医院|美容|外科|皮膚|整形|病院', t):
            letters.append(re.sub(r'[一-鿿]', '', Q._hanja.translate(t, 'substitution')))
    let_s = ''.join(letters) if any((_acro7(t) and not _word(t)) or _lower_acro(t) for t in toks) else ''
    return ' '.join(x for x in [kana_s, let_s] if len(x) >= 2)


def clean_query_aug8(q):
    c = Q.clean_query(q)
    c = re.sub(r'([キシチニヒミリギジビピ])ィ', r'\1', c)
    h = aug8(c)
    return f'{c} {h}'.strip() if h else c


if __name__ == '__main__':
    for q in ['AND美容外科医院', 'The wellness 医院', 'dod皮膚科医院 チョンダム本院', 'ON医院', 'BLS医院 明洞店',
              'Tone\'s Clinic Gangnam', 'LIENJANG BLACK GANGNAM', 'TheiA医院 明洞グローバル院', 'BB CLINIC', '4EVERクリニック弘大店']:
        print(q, '→', clean_query_aug8(q))
