"""찍으면 안심 · 병원/약 매칭 모델 (병원 A v1.1, 약 B2 + 약 정보·성분 비교)."""
from .api import match_clinic, match_drug, warmup, drug_info, match_ingredients_ja, similar_korean_drugs, compare_ingredients
__version__ = '1.2.2'   # 공개용 정리 + 병원 dev7+영문 읽기 + 약 B2 + 약 정보·성분 비교
