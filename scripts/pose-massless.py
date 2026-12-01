#!/usr/bin/env python3
"""Тела с нулевой массой в VF_POSE_LOG.

Печатает два числа: сколько РАЗНЫХ тел за прогон имели 1/m = 0 и максимум
таких тел одновременно в одном такте. Такое тело физика не двигает вообще:
оно висит там, где родилось (осколок, которому не досталось ни одного тета).
"""
import re
import sys

pat = re.compile(r"id(\d+) .*mi\(([-\d.]+),")
path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/pose.log"

ids = set()
cur = set()
per_tick = []
for ln in open(path):
    if ln.startswith("T "):
        if cur:
            per_tick.append(len(cur))
        cur = set()
        continue
    m = pat.search(ln)
    if m and float(m.group(2)) == 0.0:
        i = int(m.group(1))
        cur.add(i)
        ids.add(i)
if cur:
    per_tick.append(len(cur))
print(len(ids), max(per_tick) if per_tick else 0)
