#!/usr/bin/env python3
"""Связка поз+TR из одного VF_POSE_LOG: для каждого покоящегося тела с
заметным боковым сдвигом коррекции — печатает его контакты того такта.

Боковой = горизонтальная (XZ) составляющая. Порог по умолчанию 4 мм.
"""
import math
import re
import sys

path = sys.argv[1]
TH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.004

line_re = re.compile(
    r"^\s+(\d+) k(\d+) id(\d+) p\(([-+\d.e]+),([-\d.e+]+),([-\d.e+]+)\) "
    r"q\(([-+\d.e]+),([-\d.e+]+),([-\d.e+]+),([-\d.e+]+)\) "
    r"v\(([-+\d.e]+),([-\d.e+]+),([-\d.e+]+)\) "
    r"w\(([-+\d.e]+),([-\d.e+]+),([-\d.e+]+)\)"
    r"(?: mi\(([-+\d.e]+),([-\d.e]+)\))?(?: sl(\d))?"
    r"(?: c\(([-+\d.e]+),([-\d.e]+),([-\d.e]+)\))?"
)

# собираем такты: tick -> list of (line kind, payload)
ticks = []
cur = None
for raw in open(path, encoding="utf-8", errors="replace"):
    if raw.startswith("T "):
        if cur is not None:
            ticks.append(cur)
        cur = (int(raw.split()[1]), [])
        continue
    m = line_re.match(raw)
    if m and cur is not None:
        g = m.groups()
        p = [float(x) for x in g[3:6]]
        v = [float(x) for x in g[10:13]]
        w = [float(x) for x in g[13:16]]
        c = [float(x) if x else 0.0 for x in g[19:22]]
        cur[1].append(("pose", int(g[0]), int(g[2]), p, v, w, c))
    elif raw.lstrip().startswith("TR ") and cur is not None:
        cur[1].append(("TRhead", raw.strip()))
    elif cur is not None and cur[1] and cur[1][-1][0] != "tickend":
        # строки TR-разбора (c: / k-пробы / winner) — в буфер последнего TR
        last = cur[1][-1]
        if last[0] == "TRbody":
            last[1].append(raw.rstrip())
        elif last[0] == "TRhead":
            cur[1][-1] = ("TRbody", [last[1], raw.rstrip()])


def n3(x):
    return math.sqrt(sum(i * i for i in x))


events = 0
for tick, rows in ticks:
    tr = {}  # slot -> строки TR-разбора
    for r in rows:
        if r[0] == "TRbody":
            head = r[1][0]
            slot = int(head.split("slot")[1].split()[0])
            tr[slot] = r[1]
    for r in rows:
        if r[0] != "pose":
            continue
        _, slot, bid, p, v, w, c = r
        rest = n3(v) < 0.002 and n3(w) < 0.05
        lat = math.hypot(c[0], c[2])
        if not (rest and lat > TH):
            continue
        events += 1
        print(f"=== tick {tick} slot{slot} id{bid} rest, c=({c[0]*1000:+.1f},{c[1]*1000:+.1f},{c[2]*1000:+.1f})mm lat {lat*1000:.1f}mm")
        if slot in tr:
            for l in tr[slot][1:]:
                print("   ", l.strip())
        else:
            print("    (нет TR-разбора для этого слота)")
print(f"events: {events}")
