"""광고·이벤트 제목에서 병원 이름만 남기기 (검색 전 전처리).

규칙은 일반적인 미용시술 어휘로 만들었고, 시험 문장을 보고 단어를 하나씩 맞춰 넣지 않았습니다.
1) 'A | B'처럼 나뉘어 있으면 병원 표시(医院·クリニック·美容外科·皮膚科·Clinic 등)가 있는 쪽을 고름
2) 【】 안 문구, 숫자+단위, 시술·부위·홍보 어휘를 지움
3) 다 지워져 비면 원문을 그대로 씀
"""
import re, unicodedata

CLINIC_MARK = re.compile(r'医院|クリニック|美容外科|整形外科|皮膚科|病院|clinic|plastic|dermatology|의원|클리닉|성형외과|피부과', re.I)

PROC = [
    # 피부 장비·시술
    r'ポテン[ツシ][ァア]', r'リジュラン(ヒーラー|HB\w*|アイ)?', r'ジュベルック(ボリューム|アイ)?', r'ピコ(シュア|ウェイ|トーニング|フラクショナル|プラス)?\w*',
    r'(レーザー|デュアル|ジェネシス|ボディ)?トーニング', r'シュリンク(ユニバース)?', r'ウルセラ\w*', r'サーマ(クール|ジ)\w*', r'インモード\w*', r'オンダ(リフト|リフティング|プロ)?',
    r'エムフェイス', r'チタニウム(リフト)?', r'オリジオ', r'エラビエ', r'リトゥオ', r'Re2O', r'スキンブースター', r'水光注射', r'サーモン注射', r'白玉注射',
    r'ボトックス', r'ボツリヌス\w*', r'フィラー', r'ヒアルロン酸', r'ララピール', r'アクアピール', r'(マッサージ|サリチル酸|酵素)?ピーリング', r'レーザー', r'IPL',
    r'LDM', r'PRP', r'PRF', r'幹細胞', r'エクソソーム', r'点滴', r'注射', r'脱毛', r'リポット', r'ルメッカ', r'ダーマペン\d*', r'ハイドラ\w*',
    # 수술·부위
    r'(糸|切開|ミニ|ネック|フェイス)?リフト(アップ)?', r'リフティング', r'二重(まぶた)?', r'埋没', r'(四方|目頭|目尻|目上|目下|非)?切開', r'垂れ目|タレ目', r'目元|目の下|クマ取り',
    r'鼻(整形|形成)?', r'(顔面)?輪郭(手術)?', r'頬骨(縮小)?', r'エラ(削り|ボトックス)?', r'オトガイ\w*', r'両顎', r'脂肪(吸引|注入|溶解|移植|再配置)?', r'豊胸',
    r'額(縮小|挙上)?', r'植毛', r'毛髪移植', r'ヘアライン', r'ほくろ(取り|除去)?|ホクロ(除去)?', r'唇', r'顎先', r'ほうれい線', r'Eライン', r'貴族手術',
    # 고민·홍보
    r'シミ', r'くすみ', r'肝斑', r'ニキビ(跡)?', r'毛穴', r'色素(沈着)?', r'美白', r'肌(管理|質|再生|育)?', r'ツヤ肌', r'改善', r'治療', r'除去', r'施術', r'手術', r'再手術',
    r'形成', r'整形(?!外科)', r'自然(癒着)?', r'オーダーメイド', r'プレミアム', r'パッケージ', r'イベント', r'体験(価格)?', r'限定', r'特別', r'人気', r'韓国',
    r'専門医', r'専担院長', r'院長', r'睡眠', r'痛み(ダウン)?', r'オールインワン', r'スッキリ', r'(大)?容量', r'全顔', r'顔全体', r'フルフェイス', r'エネルギー',
    r'FULL\s*PACKAGE', r'PACKAGE', r'EVENT', r'3D',
]
PROC_RE = re.compile('|'.join(f'(?:{p})' for p in PROC), re.I)
UNIT_RE = re.compile(r'\d+\s*(cc|㏄|単位|ショット|shot|点|回|本|%|個|mm|cm)', re.I)
SEP_RE = re.compile(r'[\s_＿,、。・/／\-–—~〜&＆+＋!！?？]+')


def clean_query(q):
    s0 = unicodedata.normalize('NFKC', str(q)).strip()
    s = s0
    if '|' in s:
        parts = [p.strip() for p in s.split('|') if p.strip()]
        marked = [p for p in parts if CLINIC_MARK.search(p)]
        s = marked[-1] if marked else s
    s = re.sub(r'【[^】]*】|\[[^\]]*\]', ' ', s)
    s = UNIT_RE.sub(' ', s)
    s = PROC_RE.sub(' ', s)
    toks = [t for t in SEP_RE.split(s) if t and not re.fullmatch(r'\d|[\d.]*\.[\d.]*|[ぁ-ゖ]{1,2}|から|まで|\W+', t)]
    out = ' '.join(toks).strip()
    return out if len(out) >= 2 else s0


if __name__ == '__main__':
    import pandas as pd
    d = pd.read_csv('real_ad_testset_v4.csv', dtype=str)
    d = d[d.split == 'dev']
    for q in d['query']:
        c = clean_query(q)
        if c != q:
            print(f'{q[:45]:47} → {c}')


# ---------- 한국어 읽기 덧붙이기: OK→오케이, GU→지유, id→아이디, 美K→미케이 ----------
import hanja as _hanja
KO_LETTER = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ', ['에이', '비', '씨', '디', '이', '에프', '지', '에이치', '아이', '제이', '케이', '엘', '엠', '엔',
                                                    '오', '피', '큐', '알', '에스', '티', '유', '브이', '더블유', '엑스', '와이', '지']))


STOP_EN = {'the', 'and', 'of', 'dr', 'my', 'me', 'for', 'by', 'in', 'on', 'to'}


def _acro(t):
    return re.fullmatch(r'[A-Za-z]{1,3}', t) and t.lower() not in STOP_EN and (t.isupper() or len(t) <= 2)


def hangul_aug(q):
    s = unicodedata.normalize('NFKC', str(q))
    toks = re.findall(r'[A-Za-z]+|[一-鿿]+', s)
    if not any(_acro(t) for t in toks):
        return ''
    out = []
    for t in toks:
        if _acro(t):
            out.append(''.join(KO_LETTER[c] for c in t.upper()))
        elif re.fullmatch(r'[一-鿿]+', t) and not re.search(r'医院|美容|外科|皮膚|整形|病院', t):
            h = re.sub(r'[一-鿿]', '', _hanja.translate(t, 'substitution'))
            out.append(h)
    return ''.join(out)


def clean_query_aug(q):
    c = clean_query(q)
    c = re.sub(r'([キシチニヒミリギジビピ])ィ', r'\1', c)      # クリィム → クリム (작은 ィ 정리)
    a = hangul_aug(c)
    return f'{c} {a}'.strip() if len(a) >= 2 else c
