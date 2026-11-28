"""약 이름의 '소리 뼈대' (일본어 가타카나 ↔ 한국어 한글을 같은 글자로 비교하기 위함).

한글 → 로마자 (음절 단위, 연음 없음), 가타카나 → 로마자 (pykakasi), 영문은 그대로.
그다음 일본어·한국어에서 갈리는 소리를 하나로 모읍니다: f/h, g/k, d/t, z/j/ch, l/r, 장음·반복 모음, 끝의 u.
일본어 제형·단위 말(錠, 内服液, クリーム …)은 먼저 한국어로 바꿔 둡니다 (함량·제형 단서가 그대로 쓰이도록).
"""
import re, unicodedata
import pykakasi

_k = pykakasi.kakasi()

JP_FORM = [('複合', '복합'), ('ミリグラム', 'mg'), ('ミリ', 'mg'), ('グラム', 'g'), ('内服液', '내복액'), ('外用液', '외용액'), ('点眼液', '점안액'),
           ('軟膏', '연고'), ('錠', '정'), ('液', '액'), ('カプセル', '캡슐'), ('クリーム', '크림'), ('ジェル', '겔'), ('ゲル', '겔'),
           ('パッチ', '패치'), ('顆粒', '과립'), ('シロップ', '시럽'), ('ドリンク', '드링크'), ('ジョン', '정')]
KANA = re.compile(r'[぀-ヿㇰ-ㇿ一-鿿]')

CHO = ['k', 'kk', 'n', 'd', 'tt', 'r', 'm', 'b', 'pp', 's', 'ss', '', 'j', 'jj', 'ch', 'k', 't', 'p', 'h']
JUNG = ['a', 'e', 'ya', 'ye', 'o', 'e', 'yo', 'ye', 'o', 'wa', 'we', 'we', 'yo', 'u', 'wo', 'we', 'wi', 'yu', 'u', 'ui', 'i']
JONG = ['', 'k', 'k', 'k', 'n', 'n', 'n', 't', 'r', 'k', 'm', 'r', 'r', 'r', 'p', 'r', 'm', 'p', 'p', 't', 't', 'n', 't', 't', 'k', 't', 'p', 't']


def has_kana(s):
    return bool(KANA.search(str(s)))


def jp_forms_to_ko(s):
    s = unicodedata.normalize('NFKC', str(s))
    for a, b in JP_FORM:
        s = s.replace(a, b)
    return s


def hangul_roma(s):
    out = []
    for ch in s:
        o = ord(ch) - 0xAC00
        if 0 <= o < 11172:
            out.append(CHO[o // 588] + JUNG[(o % 588) // 28] + JONG[o % 28])
        else:
            out.append(ch)
    return ''.join(out)


def kana_roma(s):
    r = ''.join(x['hepburn'] for x in _k.convert(s))
    return r.replace('jie', 'je').replace('chie', 'che').replace('fie', 'fe').replace('vu', 'bu')


def to_roma(s):
    s = unicodedata.normalize('NFKC', str(s)).lower()
    s = re.sub(r'[®™]', '', s)
    s = re.sub(r'[\u3040-\u30ff\u31f0-\u31ff\u4e00-\u9fff]+', lambda m: kana_roma(m.group(0)), s)   # 가나·한자 부분만
    return hangul_roma(s)


def skeleton(s):
    r = to_roma(s)
    r = re.sub(r'[^a-z]', '', r)
    for a, b in [('ch', 'j'), ('sh', 's'), ('ts', 't'), ('ph', 'h'), ('f', 'h'), ('v', 'b'), ('g', 'k'), ('d', 't'), ('z', 'j'),
                 ('l', 'r'), ('q', 'k'), ('x', 'ks'), ('c', 'k')]:
        r = r.replace(a, b)
    r = re.sub(r'([kstnhmrjbp])w', r'\1', r)          # 훼(hwe) ↔ フェ(he)
    r = re.sub(r'([aeiou])\1+', r'\1', r)              # 장음 ー, 반복 모음
    r = r.replace('ou', 'o').replace('ei', 'e')
    r = re.sub(r'(.)\1+', r'\1', r)                    # kk, ss, nn …
    r = re.sub(r'([kstrmjbph])u(?=[kstrmjbph]|$)', r'\1', r)   # 일본어가 덧붙이는 u (スタ → sta)
    r = re.sub(r'([tj])o(?=[kstrmjbph]|$)', r'\1', r)          # ト·ド 끝의 o
    return r


def hangul_variants(s):
    """일본어는 ㅐ를 ア로, ㅓ를 ア로도 적습니다 (애크논 → アクノン). 명단 쪽에 변형 뼈대를 함께 둡니다."""
    out = {s}
    for ch in set(s):
        o = ord(ch) - 0xAC00
        if 0 <= o < 11172 and (o % 588) // 28 in (1, 4):          # ㅐ, ㅓ → ㅏ
            out.add(s.replace(ch, chr(0xAC00 + (o // 588) * 588 + o % 28)))
    return out


def consonants(sk):
    return re.sub(r'[aeiouy]', '', sk)
