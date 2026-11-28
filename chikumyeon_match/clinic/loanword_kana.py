"""영어 이름 → 일본어 가타카나 (외래어식) 변환.

병원 명단의 공식 영어 별칭(alias_en: 관광공사·병원 홈페이지)에서 브랜드 부분만 남겨
일본 광고가 쓰는 '영어를 일본어로 적은' 형태를 만듭니다. (예: ZERO → ゼロ, classone → クラスワン)
1) 영어 단어 사전(alkana)  2) 사전에 없으면 로마자 읽기  3) 짧은 대문자 약자는 알파벳 읽기(ES → イーエス)
"""
import re
import alkana

GENERIC_EN = re.compile(r'\b(clinic|clinc|klinik|plastic|surgery|surgical|aesthetic|aesthetics|dermatology|dermatologic|skin|'
                        r'medical|center|centre|hospital|beauty clinic|cosmetic|the|of|and|&|ps|ds|gangnam|seoul|myeongdong|'
                        r'hongdae|sinsa|apgujeong|cheongdam|branch|main|korea)\b', re.I)
LETTER = {'A': 'エー', 'B': 'ビー', 'C': 'シー', 'D': 'ディー', 'E': 'イー', 'F': 'エフ', 'G': 'ジー', 'H': 'エイチ', 'I': 'アイ',
          'J': 'ジェー', 'K': 'ケー', 'L': 'エル', 'M': 'エム', 'N': 'エヌ', 'O': 'オー', 'P': 'ピー', 'Q': 'キュー', 'R': 'アール',
          'S': 'エス', 'T': 'ティー', 'U': 'ユー', 'V': 'ブイ', 'W': 'ダブリュー', 'X': 'エックス', 'Y': 'ワイ', 'Z': 'ゼット'}
FIX = {'クリニク': 'クリニック', 'ドゥレス': 'ドレス', 'ヘァー': 'ヘア', 'ラブ': 'ラボ'}

# 로마자 → 가타카나 (단순 음절 단위; 영어 철자에 대충 맞는 수준)
ROMA = {}
for c, row in {'': 'アイウエオ', 'k': 'カキクケコ', 's': 'サシスセソ', 't': 'タチツテト', 'n': 'ナニヌネノ', 'h': 'ハヒフヘホ',
               'm': 'マミムメモ', 'y': 'ヤイユエヨ', 'r': 'ラリルレロ', 'l': 'ラリルレロ', 'w': 'ワウィウウェヲ', 'g': 'ガギグゲゴ',
               'z': 'ザジズゼゾ', 'j': 'ジャジジュジェジョ', 'd': 'ダディドゥデド', 'b': 'バビブベボ', 'p': 'パピプペポ', 'v': 'バビブベボ',
               'f': 'ファフィフフェフォ', 'c': 'カシクセコ'}.items():
    pass
V = 'aiueo'
BASE = {'': 'アイウエオ', 'k': 'カキクケコ', 's': 'サシスセソ', 't': 'タティトゥテト', 'n': 'ナニヌネノ', 'h': 'ハヒフヘホ', 'm': 'マミムメモ',
        'y': 'ヤイユイェヨ', 'r': 'ラリルレロ', 'l': 'ラリルレロ', 'g': 'ガギグゲゴ', 'z': 'ザジズゼゾ', 'd': 'ダディドゥデド', 'b': 'バビブベボ',
        'p': 'パピプペポ', 'v': 'バビブベボ', 'c': 'カシクセコ', 'w': 'ワウィウウェウォ', 'f': 'ファフィフフェフォ', 'j': 'ジャジジュジェジョ'}
SINGLE = {'k': 'ク', 's': 'ス', 't': 'ト', 'n': 'ン', 'm': 'ム', 'r': 'ル', 'l': 'ル', 'g': 'グ', 'z': 'ズ', 'd': 'ド', 'b': 'ブ', 'p': 'プ',
          'v': 'ブ', 'c': 'ク', 'f': 'フ', 'h': '', 'w': 'ウ', 'y': 'イ', 'x': 'クス', 'j': 'ジ', 'q': 'ク'}


def _split_kana(s):
    import regex
    return regex.findall(r'\X', s)


def roma_to_kana(w):
    w = w.lower()
    out, i = '', 0
    while i < len(w):
        ch = w[i]
        if ch in V:
            out += 'アイウエオ'[V.index(ch)]; i += 1; continue
        if i + 1 < len(w) and w[i + 1] in V and ch in BASE:
            row = BASE[ch]
            vi = V.index(w[i + 1])
            # 2글자 가나(ティ·ドゥ 등)가 섞인 줄은 5칸으로 다시 나눔
            cells = re.findall(r'.[ァィゥェォャュョ]?', row) if len(row) > 5 else list(row)
            out += cells[vi] if vi < len(cells) else ''
            i += 2; continue
        if i + 1 < len(w) and ch == w[i + 1] and ch not in V + 'n':
            out += 'ッ'; i += 1; continue
        out += SINGLE.get(ch, ''); i += 1
    return out


def word_kana(w):
    if re.fullmatch(r'\d+', w):
        return [w]
    outs = []
    k = alkana.get_kana(w.lower()) if len(w) >= 3 else None
    if k:
        outs.append(FIX.get(k, k))
    if re.fullmatch(r'[A-Z]{1,4}', w) and (len(w) <= 2 or not re.search('[AEIOU]', w)):
        outs.append(''.join(LETTER[c] for c in w))
    if not k:
        r = roma_to_kana(w)
        if r:
            outs.append(r)
    return outs or ['']


def english_brand_kana(alias_en):
    """'ZERO CLINIC / Zero Clinic Gangnam' → {'ゼロ'} 같은 가타카나 브랜드 후보들."""
    res = set()
    for a in re.split(r'\s*/\s*', str(alias_en)):
        a = re.sub(r'[()·.\-]', ' ', a)
        a = GENERIC_EN.sub(' ', a)
        words = [w for w in re.split(r'\s+', a) if w]
        if not words or len(words) > 4:
            continue
        # 붙여 쓴 합성어(classone)는 사전에 없으면 두 단어로 쪼개 보기
        opts = [[]]
        for w in words:
            ks = word_kana(w)
            if not alkana.get_kana(w.lower()) and len(w) >= 6 and w.isalpha():
                for cut in range(3, len(w) - 2):
                    a1, a2 = alkana.get_kana(w[:cut].lower()), alkana.get_kana(w[cut:].lower())
                    if a1 and a2:
                        ks = [FIX.get(a1, a1) + FIX.get(a2, a2)] + ks
                        break
            opts = [o + [k] for o in opts for k in ks[:2]]
        for o in opts[:4]:
            s = ''.join(o)
            if len(s) >= 2:
                res.add(s)
    return sorted(res)


if __name__ == '__main__':
    for a in ['classone clinic', 'ZERO CLINIC', 'OUR Plastic surgery clinic', 'Planner Plastic Surgery Clinic', '345 PLASTIC SURGERY CLINIC',
              'Dress plastic surgery', 'Balance LAB', 'VandS Hair Clinic', 'ES CHEONGDAM PLASTIC SURGERY / ESCHEONGDAM CLINIC',
              'Personal Beauty GU clinic', 'upic clinic', 'MIKCLINIC / Mi·K Clinic', 'Wellness clinic']:
        print(a, '→', english_brand_kana(a))


# ---------- 한국어 외래어 표기 → 일본어 외래어 표기 (영어 이름이 명단에 없는 병원용) ----------
# 한국어로 적힌 외래어(앤드, 아우어, 유어, 제로)를 영어 원어를 거치지 않고 일본식으로 옮깁니다.
# ㅐ·ㅓ·ㅡ처럼 두 나라가 다르게 적는 소리는 후보를 여러 개 만듭니다 (앤드→アンド/エンド, 어→ア/オ, 스→ス).
CHO = ['k', 'k', 'n', 'd', 't', 'r', 'm', 'b', 'b', 's', 's', '', 'z', 'z', 'ch', 'k', 't', 'p', 'h']
CHO_ALT = {3: ['d', 't'], 12: ['z', 'j'], 17: ['p', 'f'], 7: ['b', 'v']}
JUNG = [['a'], ['a', 'e'], ['ya'], ['ye'], ['a', 'o'], ['e'], ['yo'], ['ye'], ['o'], ['wa'], ['we'], ['we'], ['yo'], ['u'], ['wo', 'wa'],
        ['we'], ['wi'], ['yu'], ['', 'u'], ['i'], ['i']]
JONG = ['', 'k', 'k', 'k', 'n', 'n', 'n', 't', 'l', 'l', 'l', 'l', 'l', 'l', 'l', 'l', 'm', 'b', 'b', 't', 't', 'n', 't', 't', 'k', 't', 'p', 't']
SMALL_END = {'': ''}


def _syllables(word):
    out = []
    for ch in word:
        o = ord(ch) - 0xAC00
        if 0 <= o < 11172:
            out.append((o // 588, (o % 588) // 28, o % 28))
        else:
            out.append(None)
    return out


def hangul_loan_kana(brand, max_variants=4):
    """'앤드' → ['アンド', 'エンド'], '아우어' → ['アウア', 'アウオ'] (원어를 몰라도 되는 근사)."""
    syl = _syllables(re.sub(r'\s', '', brand))
    if not syl or any(s is None for s in syl):
        return []
    slots = []
    for k, (c, v, j) in enumerate(syl):
        cons = CHO_ALT.get(c, [CHO[c]])
        vows = JUNG[v]
        # ㅡ가 끝 글자가 아니면 보통 받침 같은 자음(스→s); 끝이어도 일본어는 ス·ド처럼 붙으므로 'u'/''
        fin = JONG[j]
        slots.append([(c0, v0, fin) for c0 in cons for v0 in vows])
    variants = [[s[0] for s in slots]]
    for k, sl in enumerate(slots):         # 한 자리씩만 바꾼 변형 (조합 폭발 방지)
        for alt in sl[1:]:
            v = list(variants[0]); v[k] = alt
            variants.append(v)
    out = []
    for v in variants:
        roma = ''
        for c0, v0, fin in v:
            if c0 == 'ch':
                roma += 'ch' + (v0 or '')
            else:
                roma += c0 + v0
            roma += fin
        roma = roma.replace('lr', 'l').replace('nr', 'nn').replace('ch', 'ty')
        k = roma_to_kana(roma).replace('ティア', 'チャ').replace('ティオ', 'チョ').replace('ティウ', 'チュ').replace('ティイ', 'チ')
        if k and k not in out:
            out.append(k)
        if brand.startswith('더') and k and k[:1] in 'ダドタト' and ('ザ' + k[1:]) not in out:   # 더(The) → ザ
            out.append('ザ' + k[1:])
        if len(out) >= max_variants + 1:
            break
    return out


if __name__ == '__main__':
    for b in ['앤드', '아우어', '유어', '제로', '클래스원', '플래너', '밸런스랩', '더웰니스', '드레스', '메이드영', '리엔장', '바탕', '삼사오']:
        print(b, hangul_loan_kana(b))
