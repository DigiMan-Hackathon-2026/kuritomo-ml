"""한국 약 브랜드(한글) → 일본인이 적을 법한 가타카나 (합성 연습 문제용).
음절마다 (첫소리, 모음, 받침)을 가타카나로 옮기고, 일본어 표기에서 흔한 흔들림을 무작위로 섞습니다:
장음(ー) 넣기, 받침 ㄹ을 ル/ール로, ㅅ·ㅈ 계열 ジェ/ゼ, ㅎ+ㅜ계열 フ, 마지막 음절 생략 없음.
"""
import random

ROW = {'': 'アイウエオ', 'k': 'カキクケコ', 'g': 'ガギグゲゴ', 'n': 'ナニヌネノ', 'd': 'ダディドゥデド', 't': 'タティトゥテト',
       'r': 'ラリルレロ', 'm': 'マミムメモ', 'b': 'バビブベボ', 'p': 'パピプペポ', 's': 'サシスセソ', 'j': 'ジャジジュジェジョ',
       'ch': 'チャチチュチェチョ', 'h': 'ハヒフヘホ', 'f': 'ファフィフフェフォ'}
V = 'aiueo'


def _kana(row, v):
    s = ROW[row]
    if row in ('d', 't'):
        parts = [s[0], s[1:3], s[3:5], s[5], s[6]]
    elif row in ('j', 'ch', 'f'):
        parts = [s[0:2], s[2], s[3:5], s[5:7], s[7:9]]
    else:
        parts = list(s)
    return parts[V.index(v)]


ONSET = ['k', 'k', 'n', 'd', 't', 'r', 'm', 'b', 'p', 's', 's', '', 'j', 'j', 'ch', 'k', 't', 'p', 'h']
# 모음: (반모음, 기본 모음)
NUC = [('', 'a'), ('', 'e'), ('y', 'a'), ('y', 'e'), ('', 'o'), ('', 'e'), ('y', 'o'), ('y', 'e'), ('', 'o'), ('w', 'a'), ('w', 'e'),
       ('w', 'e'), ('y', 'o'), ('', 'u'), ('w', 'o'), ('w', 'e'), ('w', 'i'), ('y', 'u'), ('', 'u'), ('', 'i'), ('', 'i')]
CODA = ['', 'k', 'k', 'k', 'n', 'n', 'n', 't', 'r', 'k', 'm', 'r', 'r', 'r', 'p', 'r', 'm', 'p', 'p', 't', 't', 'n', 't', 't', 'k', 't', 'p', 't']
SMALL = {'a': 'ャ', 'u': 'ュ', 'o': 'ョ', 'e': 'ェ'}
CODA_K = {'k': 'ク', 'n': 'ン', 't': 'ッ', 'r': 'ル', 'm': 'ム', 'p': 'プ'}


def syl(ch, rng):
    o = ord(ch) - 0xAC00
    if not 0 <= o < 11172:
        return ch
    c, (g, v), f = ONSET[o // 588], NUC[(o % 588) // 28], CODA[o % 28]
    if c == 'h' and g == 'w':
        c, g = 'f', ''
    if g == 'y':
        out = ('イ' + SMALL.get(v, '') if c == '' else _kana(c, 'i') + SMALL.get(v, 'ェ')) if v != 'i' else _kana(c or '', 'i')
        if c == '':
            out = {'a': 'ヤ', 'u': 'ユ', 'o': 'ヨ', 'e': 'イェ'}[v]
    elif g == 'w':
        out = ('ワ' if v == 'a' else 'ウ' + {'e': 'ェ', 'i': 'ィ', 'o': 'ォ'}[v]) if c == '' else _kana(c, v)
    else:
        out = _kana(c, v)
    if f:
        if f == 'r' and rng.random() < 0.4:
            out += 'ー' + 'ル'
        elif f == 't' and rng.random() < 0.5:
            out += 'ト'
        else:
            out += CODA_K[f]
    elif rng.random() < 0.15:
        out += 'ー'
    return out


def brand_to_kana(brand, rng=None):
    rng = rng or random.Random(0)
    s = ''.join(syl(ch, rng) for ch in brand)
    if rng.random() < 0.3:
        s = s.replace('ジェ', 'ゼ')
    return s


JP_OF_FORM = {'정': ['錠', ''], '액': ['液', '内服液', ''], '내복액': ['内服液', '液'], '캡슐': ['カプセル', ''], '연질캡슐': ['カプセル', ''],
              '크림': ['クリーム'], '겔': ['ゲル', 'ジェル'], '연고': ['軟膏', ''], '시럽': ['シロップ'], '과립': ['顆粒', ''],
              '외용액': ['外用液'], '점안액': ['点眼液'], '패치': ['パッチ']}
