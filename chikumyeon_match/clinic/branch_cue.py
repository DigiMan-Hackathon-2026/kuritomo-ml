"""지점 단서: 표기 속 지역명(明洞·ミョンドン·Myeong Dong·명동 …)으로 같은 브랜드의 지점을 고르기.

- 1위 후보가 지점이 여럿인 브랜드일 때만 작동
- 후보 중 같은 브랜드이면서 그 지역에 있는 지점이 있으면 그쪽으로 바꿈
- 지역 단서는 있는데 그 지역 지점이 명단에 없으면 → 확정하지 않음(브랜드 확인으로)
지역 사전은 서울 주요 미용 상권 이름을 일본어·영어·한국어로 적은 일반 목록입니다.
"""
import re, unicodedata
import numpy as np

AREAS = {
    '명동': (r'明洞|ミョンドン|ミョンドン|myeong\s*-?dong|명동|乙支路|ウルチロ', r'명동|^중구$', r'명동|남대문로|충무로|을지로|회현|퇴계로'),
    '홍대': (r'弘大|ホンデ|hongdae|hongik|홍대|新村|シンチョン|sinchon|신촌', r'홍대|신촌', r'마포구 (동교동|서교동|양화로|와우산로|노고산동)|서대문구 (창천동|신촌)'),
    '신논현': (r'新論峴|シンノンヒョン|sinnonhyeon|신논현', r'신논현', r'강남대로 4[6-9]\d|논현동'),
    '강남': (r'江南(?!区)|カンナム|gangnam|강남(?!구)', r'강남', r'강남대로 [34]\d\d|역삼동|서초동'),
    '압구정': (r'狎[鴎鷗]亭|押鴎亭|アックジョン|アッグジョン|apgujeong|압구정', r'압구정', r'압구정로|신사동'),
    '청담': (r'清潭|チョンダム|cheongdam|청담', r'청담', r'청담동'),
    '신사': (r'新沙|シンサ|sinsa|신사', r'신사', r'신사동'),
    '동대문': (r'東大門|トンデムン|dongdaemun|동대문|清凉里|チョンニャンニ', r'동대문|청량리', r'동대문구'),
    '잠실': (r'蚕室|チャムシル|jamsil|잠실', r'잠실', r'송파구'),
    '목동': (r'木洞|モクトン|mokdong|목동', r'목동', r'양천구'),
}
OTHER_PREFIX = re.compile(r'^(명동|홍대|신촌|신논현|강남|압구정|청담|신사|동대문|잠실|목동|도곡|삼성)')


def detect(q):
    s = unicodedata.normalize('NFKC', str(q))
    return [a for a, (pat, _, _) in AREAS.items() if re.search(pat, s, re.I)]


def in_area(pool, j, a):
    _, name_kw, addr_re = AREAS[a]
    name = str(pool.name[j])
    if re.search(name_kw, name):
        return True
    m = OTHER_PREFIX.match(name)
    if m and not re.search(name_kw, m.group(1)):   # 다른 지역명이 이름에 박혀 있으면 아님
        return False
    loc = f"{pool.sigungu[j]} {pool.addr[j]}"
    return bool(re.search(addr_re, loc)) or bool(re.fullmatch(name_kw.replace('|^', '|'), str(pool.sigungu[j])))


def apply(queries, pick, q, c, raw, pool, BG, BG_N):
    """반환: 새 1위, 지점을 바꾼 표시, 지역 단서는 있으나 맞는 지점이 없는 표시."""
    pick = pick.copy()
    moved = np.zeros(len(pick), bool); nobranch = np.zeros(len(pick), bool)
    for i, qq in enumerate(queries):
        areas = detect(qq)
        j0 = pick[i]
        if not areas or BG_N[j0] <= 1:
            continue
        sc_map = dict(zip(c[q == i], raw[q == i]))
        same = [(sc_map.get(j, -1.0), j) for j in np.where(BG == BG[j0])[0]]
        ok = [(s, j) for s, j in same if any(in_area(pool, j, a) for a in areas)]
        named = [(s, j) for s, j in ok if any(re.search(AREAS[a][1], str(pool.name[j])) for a in areas)]
        if ok:
            j1 = max(named or ok)[1]
            if j1 != j0:
                pick[i] = j1; moved[i] = True
        else:
            nobranch[i] = True
    return pick, moved, nobranch


# ---------- 숫자 단서: 345 ↔ 삼사오 / 365 ----------
SINO = dict(zip('공영일이삼사오육칠팔구', '00123456789'))


def name_numbers(name):
    s = str(name)
    nums = set(re.findall(r'\d{2,}', s))
    run = re.findall(r'[공영일이삼사오육칠팔구]{3,}', s)      # 한자어 숫자 읽기 3글자 이상(삼사오)
    nums |= {''.join(SINO[c] for c in r) for r in run}
    return nums


def apply_numbers(queries, pick, q, c, raw, pool):
    """표기에 두 자리 이상 숫자가 있으면: 숫자가 같은 병원으로, 숫자가 다른 병원은 피함."""
    pick = pick.copy(); moved = np.zeros(len(pick), bool)
    NN = [name_numbers(n) for n in pool.name]
    for i, qq in enumerate(queries):
        qn = set(re.findall(r'\d{2,}', unicodedata.normalize('NFKC', str(qq))))
        if not qn:
            continue
        if NN[pick[i]] & qn:
            continue
        sc_map = dict(zip(c[q == i], raw[q == i]))
        same = [(sc_map.get(j, -1.0), j) for j in range(len(NN)) if NN[j] & qn]
        if len(same) >= 1:
            j1 = max(same)[1]
            if j1 != pick[i]:
                pick[i] = j1; moved[i] = True
    return pick, moved
