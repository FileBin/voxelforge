#!/usr/bin/env python3
"""Сверка двух логов поз (`VF_POSE_LOG`): общие такты, тела по УСТОЙЧИВОМУ id.

    scripts/pose-diff.py A.log B.log [с_такта] [по_такт]

Печатает первое расхождение (порог 1e-3 м), максимум |Δpos| и |Δω| по общим
тактам, число тел, которых нет во втором логе, и вердикт по допуску приёмки
снимка (1e-3 м / 1e-2 1/с). Код возврата 0 — в допуске.

Тела сравниваются по `id`, а не по слоту: слот переиспользуется (осколок
наследует слот родителя), и по слоту «скачок» виделся бы там, где тело
сменилось.
"""
import math
import re
import sys

LINE = re.compile(
    r"^\s+(\d+) k(\d) id(\d+) p\(([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+)\) "
    r"q\(([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+)\) "
    r"v\(([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+)\) "
    r"w\(([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+)\) "
    r"mi\(([-\d.eE+]+),([-\d.eE+]+)\) s(\d)"
)
TOL_P, TOL_W = 1e-3, 1e-2


def load(path):
    out = {}
    tick = None
    with open(path) as f:
        for ln in f:
            if ln.startswith("T "):
                tick = int(ln.split()[1])
                out[tick] = {}
                continue
            m = LINE.match(ln)
            if m and tick is not None:
                g = m.groups()
                out[tick][int(g[2])] = (
                    tuple(float(g[i]) for i in (3, 4, 5)),   # pos
                    tuple(float(g[i]) for i in (13, 14, 15)),  # ω
                )
    return out


def main():
    a = load(sys.argv[1])
    b = load(sys.argv[2])
    lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    hi = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
    common = [t for t in sorted(set(a) & set(b)) if lo <= t <= hi]
    if not common:
        print("нет общих тактов")
        return 2

    worst_p = (0.0, None)
    worst_w = (0.0, None)
    first = None
    missing = 0
    for t in common:
        for bid, (pa, wa) in a[t].items():
            got = b[t].get(bid)
            if got is None:
                missing += 1
                continue
            pb, wb = got
            dp = math.dist(pa, pb)
            dw = math.dist(wa, wb)
            if dp > worst_p[0]:
                worst_p = (dp, (t, bid))
            if dw > worst_w[0]:
                worst_w = (dw, (t, bid))
            if first is None and dp > TOL_P:
                first = (t, dp, dw)

    print(f"  общих тактов {len(common)} ({common[0]}…{common[-1]}) · тел без пары {missing}")
    print(f"  первое расхождение >{TOL_P} м: {first}")
    print(f"  макс |Δpos| = {worst_p[0]:.6g} м на {worst_p[1]}")
    print(f"  макс |Δω|   = {worst_w[0]:.6g} 1/с на {worst_w[1]}")
    ok = worst_p[0] <= TOL_P and worst_w[0] <= TOL_W and missing == 0
    print(f"  вердикт по допуску ({TOL_P} м / {TOL_W} 1/с): {'СХОДИТСЯ' if ok else 'РАСХОЖДЕНИЕ'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
