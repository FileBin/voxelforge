#!/usr/bin/env python3
"""Дрейф в покое: тела, уезжающие вбок, пока |v| и |w| нулевые.

Формат — VF_POSE_LOG. Тело «в покое» на такте, если |v| < 2 мм/с и |ω| < 0.05.
Ищем максимальный горизонтальный (XZ) сдвиг на окнах покоя >= MIN тактов;
сдвиг коррекции c НЕ вычитается — дефект и есть перемещение позы.
Вертикальная составляющая печатается отдельно (просадка в пол).
"""
import math
import re
import sys

path = sys.argv[1]
VMAX, WMAX, MIN, TH = 0.002, 0.05, 40, 0.005
MODE = 'win' if (len(sys.argv) > 4 and sys.argv[4] == 'win') else 'pair'
if len(sys.argv) > 2:
    MIN = int(sys.argv[2])
if len(sys.argv) > 3:
    TH = float(sys.argv[3])

line_re = re.compile(
    r"^\s+(\d+) k(\d+) id(\d+) p\(([-+\d.e]+),([-\d.e+]+),([-\d.e+]+)\) "
    r"q\(([-+\d.e]+),([-\d.e+]+),([-\d.e+]+),([-\d.e+]+)\) "
    r"v\(([-+\d.e]+),([-\d.e+]+),([-\d.e+]+)\) "
    r"w\(([-+\d.e]+),([-\d.e+]+),([-\d.e+]+)\)"
    r"(?: mi\(([-+\d.e]+),([-\d.e]+)\))?(?: sl(\d))?"
    r"(?: c\(([-+\d.e]+),([-\d.e]+),([-\d.e]+)\))?"
)

series = {}  # id -> list[(tick, p, v, w, c)]
tick = 0
for raw in open(path, encoding="utf-8", errors="replace"):
    if raw.startswith("T "):
        tick = int(raw.split()[1])
        continue
    m = line_re.match(raw)
    if not m:
        continue
    g = [float(x) if x not in (None, "") else 0.0 for x in m.groups()]
    p = g[3:6]
    v = g[10:13]
    w = g[13:16]
    c = g[19:22]
    series.setdefault(int(m.group(3)), []).append((tick, p, v, w, c))

def n3(x):
    return math.sqrt(sum(i * i for i in x))

def rest(row):
    return n3(row[2]) < VMAX and n3(row[3]) < WMAX

seen = set()
flagged = 0
for bid, s in series.items():
    if MODE == 'win':
        runs, run = [], []
        for r in s:
            if rest(r):
                run.append(r)
            else:
                if len(run) >= 2:
                    runs.append(run)
                run = []
        if len(run) >= 2:
            runs.append(run)
        best = (0.0, None, None, None)
        for run in runs:
            for i in range(len(run)):
                for j in range(i + 1, len(run)):
                    if run[j][0] - run[i][0] > 100:
                        break
                    d = math.hypot(run[j][1][0] - run[i][1][0], run[j][1][2] - run[i][1][2])
                    if d > best[0]:
                        best = (d, run[i], run[j], run)
        if best[0] > TH:
            flagged += 1
            d, i0, j0, run = best
            mx = max(max(abs(x) for x in r[4]) for r in run)
            print(f"id{bid}: drift {d*1000:.1f}mm over {j0[0]-i0[0]} ticks "
                  f"(НЕПРЕРЫВНЫЙ покой {i0[0]}..{j0[0]}), dy {abs(j0[1][1]-i0[1][1])*1000:.1f}mm, "
                  f"p {tuple(round(x,3) for x in i0[1])} -> {tuple(round(x,3) for x in j0[1])}, "
                  f"max|c| {mx*1000:.1f}mm")
        continue
    rest_idx = [i for i, r in enumerate(s) if rest(r)]
    worst = (0.0, None, None)
    for ai in range(len(rest_idx)):
        i = rest_idx[ai]
        for bj in range(ai + 1, len(rest_idx)):
            j = rest_idx[bj]
            span = s[j][0] - s[i][0]
            if span > 100:
                break
            dxz = math.hypot(s[j][1][0] - s[i][1][0], s[j][1][2] - s[i][1][2])
            if dxz > worst[0]:
                worst = (dxz, i, j)
    if worst[1] is None or worst[0] <= TH:
        continue
    i, j = worst[1], worst[2]
    dy = abs(s[j][1][1] - s[i][1][1])
    worstc = max((max(abs(x) for x in s[k][4]) for k in range(i, j + 1)), default=0.0)
    flagged += 1
    print(
        f"id{bid}: drift {worst[0]*1000:.1f}mm over {s[j][0]-s[i][0]} ticks "
        f"(покой на {s[i][0]} и {s[j][0]}), dy {dy*1000:.1f}mm, "
        f"p {tuple(round(x,3) for x in s[i][1])} -> {tuple(round(x,3) for x in s[j][1])}, "
        f"max|c| {worstc*1000:.1f}mm"
    )
print(f"scanned {len(series)} ids, flagged: {flagged}")
