#!/usr/bin/env python3
"""Размах y и сдвиг коррекции по id тела из лога поз (VF_POSE_LOG).

  spread <log> <id> [last_n]

Печатает: тактов с телом, y-размах за последние N тактов (мкм/мм), последний
y, флаг сна в последнем такте, максимум |c| в покое.
"""
import re
import sys

path = sys.argv[1]
bid = int(sys.argv[2])
last_n = int(sys.argv[3]) if len(sys.argv) > 3 else 100

line_re = re.compile(
    r"^\s+(\d+) k(\d+) id(\d+) p\(([-+\d.e]+),([-+\d.e]+),([-+\d.e]+)\) "
    r"q\(([-+\d.e]+),([-+\d.e]+),([-+\d.e]+),([-+\d.e]+)\) "
    r"v\(([-+\d.e]+),([-+\d.e]+),([-+\d.e]+)\) "
    r"w\(([-+\d.e]+),([-+\d.e]+),([-+\d.e]+)\)"
    r" mi\(([-+\d.e]+),([-+\d.e]+)\) sl(\d+) c\(([-+\d.e]+),([-+\d.e]+),([-+\d.e]+)\)"
)

rows = []
tick = -1
for ln in open(path, errors="replace"):
    if ln.startswith("T "):
        tick = int(ln.split()[1])
        continue
    m = line_re.match(ln)
    if not m:
        continue
    if int(m.group(3)) != bid:
        continue
    y = float(m.group(5))
    vy = float(m.group(12))
    vx = float(m.group(11))
    vz = float(m.group(13))
    sl = int(m.group(19))
    c = [float(m.group(20)), float(m.group(21)), float(m.group(22))]
    rows.append((tick, y, (vx, vy, vz), sl, c))

if not rows:
    print(f"id {bid}: НЕТ СТРОК в {path}")
    sys.exit(1)

tail = rows[-last_n:]
ys = [r[1] for r in tail]
spread = max(ys) - min(ys)
t0, t1 = tail[0][0], tail[-1][0]
# покой: последние 20 тактов окна
rest = [r for r in tail[-20:] if abs(r[2][0]) < 0.02 and abs(r[2][1]) < 0.02 and abs(r[2][2]) < 0.02]
cmax = max((max(abs(x) for x in r[4]) for r in rest), default=0.0)
print(
    f"id {bid}: тактов {len(rows)} · окно {len(tail)} [{t0}..{t1}] · "
    f"размах y {spread*1000:.3f} мм · y_кон {ys[-1]:.4f} м · sl {tail[-1][3]} · "
    f"max|c| в покое {cmax*1000:.3f} мм"
)
