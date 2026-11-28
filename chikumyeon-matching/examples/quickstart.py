"""python examples/quickstart.py"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chikumyeon_match import match_clinic, match_drug, warmup

warmup()   # 서버 시작 때 한 번 (명단·색인 준비)

r = match_clinic("ホンデid限定特別価格 Re2O | ホンデid医院")
print(r['card'], r['prob'], r['top1']['name'], r['top1']['address'])

r = match_drug("베아제정")
print(r['card'], r['prob'], r['top1']['name'], r['top1']['ingredients'][:40])

# 여러 건을 한 번에 넣으면 더 빠릅니다
for x in match_clinic(["オンリフ医院", "明洞ポテンツァ | ダオ医院"]):
    print(x['card'], x['top1']['name'])
print(json.dumps(match_drug("타이레놀정500밀리그람", top_k=3), ensure_ascii=False, indent=1)[:800])
