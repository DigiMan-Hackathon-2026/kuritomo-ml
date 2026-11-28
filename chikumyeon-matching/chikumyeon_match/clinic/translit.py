"""한글 → 가타카나 / 로마자 근사 변환.
광고에서 한국 병원 이름이 일본어·영문으로 적히는 경우를 흉내 내기 위한 것으로, 정확한 표기법이 아니다.
"""

_L = ['g', 'kk', 'n', 'd', 'tt', 'r', 'm', 'b', 'pp', 's', 'ss', '', 'j', 'jj', 'ch', 'k', 't', 'p', 'h']
_V = ['a', 'ae', 'ya', 'yae', 'eo', 'e', 'yeo', 'ye', 'o', 'wa', 'wae', 'oe', 'yo', 'u', 'wo', 'we', 'wi', 'yu', 'eu', 'ui', 'i']
_T = ['', 'k', 'k', 'k', 'n', 'n', 'n', 't', 'l', 'k', 'm', 'l', 'l', 'l', 'p', 'l', 'm', 'p', 'p', 't', 't', 'ng', 't', 't', 'k', 't', 'p', 't']

# 초성 → 가타카나 행 (a, i, u, e, o)
_ROW = {
    'g': 'カキクケコ', 'kk': 'カキクケコ', 'k': 'カキクケコ',
    'n': 'ナニヌネノ', 'd': 'タチツテト', 'tt': 'タチツテト', 't': 'タチツテト',
    'r': 'ラリルレロ', 'm': 'マミムメモ', 'b': 'パピプペポ', 'pp': 'パピプペポ', 'p': 'パピプペポ',
    's': 'サシスセソ', 'ss': 'サシスセソ', '': 'アイウエオ', 'h': 'ハヒフヘホ',
}
_J = {'a': 'チャ', 'i': 'チ', 'u': 'チュ', 'e': 'チェ', 'o': 'チョ'}  # ㅈ ㅉ ㅊ
_SMALL_Y = {'a': 'ャ', 'u': 'ュ', 'o': 'ョ', 'e': 'ェ'}
_SMALL_W = {'a': 'ァ', 'i': 'ィ', 'e': 'ェ', 'o': 'ォ'}
_FINAL_KANA = {'': '', 'n': 'ン', 'ng': 'ン', 'm': 'ム', 'l': 'ル', 'k': 'ク', 't': 'ッ', 'p': 'プ'}
_IDX = {'a': 0, 'i': 1, 'u': 2, 'e': 3, 'o': 4}

# 모음 → (반모음, 기본 모음)
_VMAP = {
    'a': ('', 'a'), 'ae': ('', 'e'), 'ya': ('y', 'a'), 'yae': ('y', 'e'), 'eo': ('', 'o'), 'e': ('', 'e'),
    'yeo': ('y', 'o'), 'ye': ('y', 'e'), 'o': ('', 'o'), 'wa': ('w', 'a'), 'wae': ('w', 'e'), 'oe': ('w', 'e'),
    'yo': ('y', 'o'), 'u': ('', 'u'), 'wo': ('w', 'o'), 'we': ('w', 'e'), 'wi': ('w', 'i'), 'yu': ('y', 'u'),
    'eu': ('', 'u'), 'ui': ('w', 'i'), 'i': ('', 'i'),
}


def _split(ch):
    c = ord(ch) - 0xAC00
    if not 0 <= c < 11172:
        return None
    return _L[c // 588], _V[(c % 588) // 28], _T[c % 28]


def _kana(l, v):
    glide, base = _VMAP[v]
    if l in ('j', 'jj', 'ch'):
        return _J[base] if not glide else _J[base]
    row = _ROW[l]
    if glide == 'y':
        if l == '':
            return {'a': 'ヤ', 'u': 'ユ', 'o': 'ヨ', 'e': 'イェ', 'i': 'イ'}[base]
        return row[1] + _SMALL_Y.get(base, '')
    if glide == 'w':
        if l == '':
            return {'a': 'ワ', 'i': 'ウィ', 'e': 'ウェ', 'o': 'ウォ'}.get(base, 'ウ')
        return row[2] + _SMALL_W.get(base, '')
    if l in ('d', 'tt', 't') and base == 'i':
        return 'ティ'
    if l in ('d', 'tt', 't') and base == 'u':
        return 'トゥ'
    return row[_IDX[base]]


_VOICE = str.maketrans('カキクケコタチツテトパピプペポ', 'ガギグゲゴダヂヅデドバビブベボ')


def to_katakana(text, voiced=False, long=False):
    """voiced: 일본 표기에서 흔한 탁음(デイビュー, ジウ, ビューティー)으로. long: 받침 없는 마지막 음절 뒤에 장음(ー)."""
    out = []
    for ch in text:
        s = _split(ch)
        if not s:
            out.append(ch)
            continue
        l, v, t = s
        k = _kana(l, v)
        if voiced and l in ('j', 'jj'):
            k = k.replace('チ', 'ジ')
        elif voiced and l in ('g', 'd', 'b'):
            k = k.translate(_VOICE)
        out.append(k + _FINAL_KANA[t])
    r = ''.join(out)
    if long and r and r[-1] not in 'ンムルクップッ':
        r += 'ー'
    return r


def to_roman(text):
    out = []
    for ch in text:
        s = _split(ch)
        if not s:
            out.append(ch)
            continue
        l, v, t = s
        out.append(l + v + t)
    r = ''.join(out)
    return r[:1].upper() + r[1:]
