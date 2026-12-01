#!/usr/bin/env python3
"""Анализ VF_POSE_LOG: шаг позы против скорости, скачки |w|, энергия.

Формат строки (live.rs, VF_POSE_LOG):
    <слот> k<вид> id<id> p(x,y,z) q(w,x,y,z) v(x,y,z) w(x,y,z) mi(1/m,1/I) s<0|1>

`mi` — ФИЗИЧЕСКИЕ обратные масса и момент (сон их не обнуляет), `s1` — тело
спит. Тело без массы — это `mi(0,…) s0`, а не `s1`: раньше лог печатал рабочие
значения, и у спавших было `mi(0,0)`.

Критерии (формулировка приёмки):
  * телепорт:   |dp| > 2*|v|*dt + 1 см  (берётся большая из |v| до/после);
  * перекрут:   |w| растёт больше чем на 20 1/с за такт;
  * энергия:    ½m|v|² + ½I|w|² не растёт (кроме допуска 2 %).
Тело отслеживается по `id`, а не по слоту: слот переиспользуется при расколе,
и часть получает НОВЫЙ id вместе с новым ЦМ (это не телепорт).
"""
import math
import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/pose.log"
dt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05

line_re = re.compile(
    r"^\s+(\d+) k(\d+) id(\d+) p\(([-\d.e]+),([-\d.e]+),([-\d.e]+)\) "
    r"q\(([-\d.e]+),([-\d.e]+),([-\d.e]+),([-\d.e]+)\) "
    r"v\(([-\d.e]+),([-\d.e]+),([-\d.e]+)\) "
    r"w\(([-\d.e]+),([-\d.e]+),([-\d.e]+)\)"
    r"(?: mi\(([-\d.e]+),([-\d.e]+)\))?(?: s(\d))?"
)


def norm(v):
    return math.sqrt(sum(x * x for x in v))


ticks = []
cur = None
for raw in open(path, encoding="utf-8", errors="replace"):
    if raw.startswith("T "):
        if cur is not None:
            ticks.append(cur)
        cur = (int(raw.split()[1]), {})
        continue
    m = line_re.match(raw)
    if not m or cur is None:
        continue
    g = [float(x) for x in m.groups()]
    rid = int(g[2])
    cur[1][rid] = dict(
        slot=int(g[0]), kind=int(g[1]),
        p=[g[3], g[4], g[5]], q=[g[6], g[7], g[8], g[9]],
        v=[g[10], g[11], g[12]], w=[g[13], g[14], g[15]],
        im=g[16] if len(g) > 16 else 0.0, ii=g[17] if len(g) > 17 else 0.0,
    )
if cur is not None:
    ticks.append(cur)


def energy(d):
    e = 0.0
    if d["im"] > 0.0:
        e += 0.5 * norm(d["v"]) ** 2 / d["im"]
    if d["ii"] > 0.0:
        e += 0.5 * norm(d["w"]) ** 2 / d["ii"]
    return e


print(f"тактов: {len(ticks)}, dt={dt}, тел по id: "
      f"{len({i for _, b in ticks for i in b})}")

prev = {}
worst, jumps, grow = [], [], []
for tick, bodies in ticks:
    for rid, b in bodies.items():
        pb = prev.get(rid)
        if pb is not None:
            step = norm([b["p"][k] - pb["p"][k] for k in range(3)])
            sp, sp0 = norm(b["v"]), norm(pb["v"])
            wm, wm0 = norm(b["w"]), norm(pb["w"])
            allowed = 2.0 * max(sp, sp0) * dt
            if step > allowed + 0.01:
                worst.append((step / max(allowed, 1e-9), tick, rid, b["slot"],
                              b["kind"], step, sp, sp0, wm, wm0))
            if wm - wm0 > 20.0:
                jumps.append((wm - wm0, tick, rid, b["slot"], b["kind"],
                              wm0, wm, sp0, sp))
            e1, e0 = energy(b), energy(pb)
            if e0 > 1.0 and e1 > e0 * 1.02 + 1e-3:
                grow.append((e1 / e0, tick, rid, b["slot"], b["kind"], e0, e1))
    prev = bodies

worst.sort(reverse=True)
print(f"\nТЕЛЕПОРТЫ (|dp| > 2|v|dt+1см): {len(worst)}")
hdr = (f"{'ratio':>6} {'tick':>5} {'id':>5} {'slot':>4} {'k':>2} {'step':>7}"
       f" {'|v|':>7} {'|v|pre':>7} {'|w|':>7} {'|w|pre':>7}")
print(hdr)
for r in worst[:20]:
    print(f"{r[0]:6.2f} {r[1]:5d} {r[2]:5d} {r[3]:4d} {r[4]:2d} {r[5]:7.3f}"
          f" {r[6]:7.2f} {r[7]:7.2f} {r[8]:7.1f} {r[9]:7.1f}")

jumps.sort(reverse=True)
print(f"\nСКАЧКИ |w| (>20 1/с за такт): {len(jumps)}")
print(f"{'d|w|':>7} {'tick':>5} {'id':>5} {'slot':>4} {'k':>2} {'|w|pre':>7}"
      f" {'|w|':>7} {'|v|pre':>7} {'|v|':>7} {'w*r/v':>7}")
for j in jumps[:20]:
    ratio = f"{j[6] * 0.14 / j[8]:7.3f}" if j[8] > 1e-6 else "      -"
    print(f"{j[0]:7.1f} {j[1]:5d} {j[2]:5d} {j[3]:4d} {j[4]:2d} {j[5]:7.1f}"
          f" {j[6]:7.1f} {j[7]:7.2f} {j[8]:7.2f} {ratio}")

grow.sort(reverse=True)
print(f"\nРОСТ ЭНЕРГИИ > 2 % (E>1 Дж): {len(grow)}")
for g in grow[:15]:
    print(f"  x{g[0]:6.2f} tick {g[1]:5d} id {g[2]:5d} slot {g[3]:3d} k {g[4]}"
          f"  E {g[5]:9.1f} -> {g[6]:9.1f}")

if jumps:
    _, jt, ji, *_ = jumps[0]
    print(f"\nПРОФИЛЬ id {ji} вокруг такта {jt}:")
    print(f"{'tick':>5} {'p':>27} {'|dp|':>7} {'|v|':>7} {'|w|':>7} {'E':>9}")
    pp = None
    for tick, bodies in ticks:
        if ji in bodies and abs(tick - jt) <= 8:
            b = bodies[ji]
            st = norm([b["p"][k] - pp[k] for k in range(3)]) if pp else 0.0
            print(f"{tick:5d} ({b['p'][0]:8.3f},{b['p'][1]:7.3f},{b['p'][2]:7.3f})"
                  f" {st:7.3f} {norm(b['v']):7.2f} {norm(b['w']):7.1f}"
                  f" {energy(b):9.1f}")
            pp = b["p"]
