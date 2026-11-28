"""가타카나 → 로마자 (영문 별칭과 비교하려고). 표기 흔들림을 줄이는 쪽으로 단순화했습니다.
예) デイビュー → deibyu,  ウォンジン → wonjin,  レピック → repikku → repiku
"""
import re, unicodedata

_B = {'ア': 'a', 'イ': 'i', 'ウ': 'u', 'エ': 'e', 'オ': 'o', 'カ': 'ka', 'キ': 'ki', 'ク': 'ku', 'ケ': 'ke', 'コ': 'ko',
      'サ': 'sa', 'シ': 'shi', 'ス': 'su', 'セ': 'se', 'ソ': 'so', 'タ': 'ta', 'チ': 'chi', 'ツ': 'tsu', 'テ': 'te', 'ト': 'to',
      'ナ': 'na', 'ニ': 'ni', 'ヌ': 'nu', 'ネ': 'ne', 'ノ': 'no', 'ハ': 'ha', 'ヒ': 'hi', 'フ': 'fu', 'ヘ': 'he', 'ホ': 'ho',
      'マ': 'ma', 'ミ': 'mi', 'ム': 'mu', 'メ': 'me', 'モ': 'mo', 'ヤ': 'ya', 'ユ': 'yu', 'ヨ': 'yo',
      'ラ': 'ra', 'リ': 'ri', 'ル': 'ru', 'レ': 're', 'ロ': 'ro', 'ワ': 'wa', 'ヲ': 'o', 'ン': 'n',
      'ガ': 'ga', 'ギ': 'gi', 'グ': 'gu', 'ゲ': 'ge', 'ゴ': 'go', 'ザ': 'za', 'ジ': 'ji', 'ズ': 'zu', 'ゼ': 'ze', 'ゾ': 'zo',
      'ダ': 'da', 'ヂ': 'ji', 'ヅ': 'zu', 'デ': 'de', 'ド': 'do', 'バ': 'ba', 'ビ': 'bi', 'ブ': 'bu', 'ベ': 'be', 'ボ': 'bo',
      'パ': 'pa', 'ピ': 'pi', 'プ': 'pu', 'ペ': 'pe', 'ポ': 'po', 'ヴ': 'vu'}
_SMALL = {'ャ': 'ya', 'ュ': 'yu', 'ョ': 'yo', 'ァ': 'a', 'ィ': 'i', 'ゥ': 'u', 'ェ': 'e', 'ォ': 'o'}


def kana_to_roman(s):
    s = unicodedata.normalize('NFKC', s)
    out, i = [], 0
    while i < len(s):
        ch = s[i]
        nxt = s[i + 1] if i + 1 < len(s) else ''
        if ch == 'ッ':
            i += 1
            continue                      # 촉음은 버립니다 (レピック → repiku)
        if ch == 'ー':
            i += 1
            continue                      # 장음도 버립니다
        if ch in _B:
            r = _B[ch]
            if ch == 'イ' and nxt == 'ェ':
                r = 'ye'
                i += 2
            elif nxt in _SMALL:             # キャ, ディ, ウォ 같은 조합
                sm = _SMALL[nxt]
                if sm in ('ya', 'yu', 'yo'):
                    r = (r[:-1] if r.endswith('i') else r) + sm
                    r = r.replace('shy', 'sh').replace('chy', 'ch').replace('jy', 'j')
                else:
                    r = (r[:-1] if r[-1] in 'aiueo' and len(r) > 1 else '') + sm if ch != 'ウ' else 'w' + sm
                i += 2
            else:
                i += 1
            out.append(r)
        else:
            out.append(ch)
            i += 1
    return ''.join(out)


def latin_key(s):
    """영문과 로마자를 같은 모양으로: 소문자, 글자만, 비슷한 소리 묶기."""
    s = s.lower()
    s = re.sub(r'[^a-z]', '', s)
    for a, b in [('ph', 'p'), ('f', 'p'), ('v', 'b'), ('l', 'r'), ('ee', 'i'), ('oo', 'u'), ('ou', 'u'), ('eo', 'o'),
                 ('eu', 'u'), ('ae', 'e'), ('wo', 'o'), ('shi', 'si'), ('chi', 'ji'), ('tsu', 'ju'), ('c', 'k'), ('q', 'k'),
                 ('j', 'z'), ('h', ''), ('y', 'i'), ('w', '')]:
        s = s.replace(a, b)
    s = re.sub(r'(.)\1+', r'\1', s)           # 겹글자 하나로
    s = re.sub(r'([bdgkmnprstz])u(?=[bdgkmnprstz]|$)', r'\1', s)   # 일본어가 붙인 u 모음 떼기 (クリーム → kurimu → krim)
    return s


if __name__ == '__main__':
    for k in ['デイビュー', 'ウォンジン', 'レピック', 'ヘイデイ', 'フォルテ', 'ビューティーブロッサム', 'ジウ', 'セイェ', 'オンリフ', 'プラデン']:
        print(k, kana_to_roman(k), latin_key(kana_to_roman(k)))
    for e in ['Dayview', 'Wonjin', 'Repic', 'Heyday', 'Forte', 'Beauty Blossom', 'Jiwoo', 'Seye', 'Onlif', 'Pladen']:
        print(e, latin_key(e))
