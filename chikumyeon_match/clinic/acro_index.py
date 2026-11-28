"""v1.1 검색 색인: 공개 목록 별칭 + 외래어 가타카나(dev6) + 영문 약자 별칭(dev7)."""
import dev3, dev6
from acronym import acronym_aliases
AC = {}
for _i in range(dev3.N):
    _a = acronym_aliases(dev3.pool.brand[_i])
    if _a:
        AC[_i] = _a


def index_with_acro(srcs):
    ex = dev3.alias_from(srcs)
    for i, ks in dev6.LW.items():
        ex.setdefault(i, []).extend(ks)
    for i, ks in AC.items():
        ex.setdefault(i, []).extend(ks)
    return dev3.make_index(ex)
