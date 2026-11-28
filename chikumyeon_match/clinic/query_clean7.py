"""dev7 질의 쪽 약자 읽기: 대문자 약자는 영어 낱말(ON, AND)이어도 알파벳 이름으로 한 번 더 읽어 덧붙임.
(소문자·첫 글자만 대문자인 on/and/the는 지금처럼 낱말로 봄)"""
import re, unicodedata
import query_clean as Q


def _acro7(t):
    if re.fullmatch(r'[A-Z]{2,4}', t):
        return True
    return bool(re.fullmatch(r'[A-Za-z]{1,3}', t)) and t.lower() not in Q.STOP_EN and (t.isupper() or len(t) <= 2)


def hangul_aug7(q):
    s = unicodedata.normalize('NFKC', str(q))
    toks = re.findall(r'[A-Za-z]+|[一-鿿]+', s)
    if not any(_acro7(t) for t in toks):
        return ''
    out = []
    for t in toks:
        if _acro7(t):
            out.append(''.join(Q.KO_LETTER[c] for c in t.upper()))
        elif re.fullmatch(r'[一-鿿]+', t) and not re.search(r'医院|美容|外科|皮膚|整形|病院', t):
            out.append(re.sub(r'[一-鿿]', '', Q._hanja.translate(t, 'substitution')))
    return ''.join(out)


def clean_query_aug7(q):
    c = Q.clean_query(q)
    c = re.sub(r'([キシチニヒミリギジビピ])ィ', r'\1', c)      # クリィム → クリム (dev6와 같음)
    h = hangul_aug7(c)
    return f'{c} {h}'.strip() if len(h) >= 2 else c
