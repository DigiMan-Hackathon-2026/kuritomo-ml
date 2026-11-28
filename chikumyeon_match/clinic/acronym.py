"""영문 약자 이름 읽기 (dev7).

한국 병원 이름 중 영문 약자를 한글로 적은 것(디오디=DOD, 오앤=ON, 청담오케이=청담OK, 티에스=TS)은
일본 광고에서 원래 영문(dod皮膚科, ON医院, チョンダムOK)으로 적힙니다.
명단의 한글 브랜드를 '알파벳 이름' 단위로 읽어서 영문 약자 별칭을 만듭니다. 시험지와 무관하게 명단만으로 만듭니다.
"""
import re
from translit import to_katakana

# 한국어로 적은 알파벳 이름 (흔한 표기 흔들림 포함)
NAMES = {'에이': 'A', '비': 'B', '씨': 'C', '시': 'C', '디': 'D', '이': 'E', '에프': 'F', '지': 'G', '쥐': 'G',
         '에이치': 'H', '에치': 'H', '아이': 'I', '제이': 'J', '케이': 'K', '엘': 'L', '엠': 'M', '엔': 'N', '앤': 'N',
         '오': 'O', '피': 'P', '큐': 'Q', '알': 'R', '에스': 'S', '티': 'T', '유': 'U', '브이': 'V', '더블유': 'W',
         '엑스': 'X', '와이': 'Y', '제트': 'Z', '지디': None}
NAMES = {k: v for k, v in NAMES.items() if v}
COMMON = set('이오유지비디시')        # 보통 한국어 음절과 겹치는 이름 → 이것만으로 된 짧은 이름은 조심


def parse(s):
    """s 전체를 알파벳 이름으로 나눌 수 있으면 [(한글, 영문), ...], 아니면 None. 긴 이름 먼저."""
    best = [None] * (len(s) + 1); best[0] = []
    for i in range(len(s)):
        if best[i] is None:
            continue
        for k in sorted(NAMES, key=len, reverse=True):
            if s.startswith(k, i) and (best[i + len(k)] is None or len(best[i + len(k)]) > len(best[i]) + 1):
                best[i + len(k)] = best[i] + [(k, NAMES[k])]
    return best[len(s)]


def acronym_aliases(brand):
    """한글 브랜드 → 영문 약자 별칭 목록 (없으면 [])."""
    b = re.sub(r'\s|\(.*?\)', '', str(brand))
    if not re.fullmatch(r'[가-힣]+', b or ''):
        return []
    out = []
    p = parse(b)
    if p and 2 <= len(p) <= 4:
        acro = ''.join(v for _, v in p)
        out += [acro, acro.lower()]
        amp = ''.join('&' if k == '앤' and 0 < n < len(p) - 1 else v for n, (k, v) in enumerate(p))   # 에스앤유 → S&U
        if amp != acro:
            out += [amp]
        return list(dict.fromkeys(out))
    # 앞부분은 보통 낱말(지역 이름 등), 뒷부분이 약자인 경우: 청담오케이 → 청담OK / チョンダムOK
    for cut in range(2, len(b) - 1):
        head, tail = b[:cut], b[cut:]
        q = parse(tail)
        common_ok = bool(q) and len(head) >= 3 and len(q) == 2      # 사적인아름다움지유 → …GU (앞 낱말이 길면 흔한 음절 약자도 허용)
        if q and 2 <= len(q) <= 3 and (common_ok or not all(k in COMMON for k, _ in q)):
            acro = ''.join(v for _, v in q)
            out += [head + acro, to_katakana(head) + acro]
            break
    return list(dict.fromkeys(out))


if __name__ == '__main__':
    for x in ['디오디', '오앤', '청담오케이', '티에스', '디에이', '지유', '비비', '에이비', '비티큐', '앤드', '이유', '오라', '미소', '제이준']:
        print(x, acronym_aliases(x))
