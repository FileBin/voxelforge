#!/usr/bin/env python3
"""Анализ VF_POSE_LOG: шаг позы против скорости, сдвиг коррекции, энергия.

Формат строки (live.rs, VF_POSE_LOG):
    <слот> k<вид> id<id> p(x,y,z) q(w,x,y,z) v(x,y,z) w(x,y,z) mi(1/m,1/I) sl<0|1> [c(x,y,z)]

`mi` — ФИЗИЧЕСКИЕ обратные масса и момент (сон их не обнуляет), `sl1` — тело
спит. Тело без массы — это `mi(0,…) sl0`, а не `sl1`: раньше лог печатал
рабочие значения, и у спавших было `mi(0,0)`. `c` — сдвиг позиционной
коррекции за такт: анализатор вычитает его из шага позы, поэтому честное
выталкивание не читается телепортом, а измеряется отдельно как `push`.

`c` — сдвиг, который сделала ИМЕННО позиционная коррекция (депенетрация) за
такт. Он приходит из отдельного буфера (`depenetrate.comp` → binding 4) и
обнуляется в начале каждого такта.

Критерии:
  * телепорт ФИЗИКИ: |Δp − c − v·dt| > 2·|v|·dt + 1 см. Из шага вычитается
    и ожидаемое движение скорости, и сдвиг коррекции: быстрое выталкивание —
    это `push`, а не телепорт, и красным быть не должно;
  * `push` — отдельная метрика: максимум |c| за такт и за прогон, плюс
    максимум в ПОКОЕ (|v| < 2 см/с до и после) — «дыхание» коррекции;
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
    r"^\s+(\d+) k(\d+) id(\d+) p\(([-+\d.e]+),([-+\d.e]+),([-+\d.e]+)\) "
    r"q\(([-+\d.e]+),([-+\d.e]+),([-+\d.e]+),([-+\d.e]+)\) "
    r"v\(([-+\d.e]+),([-+\d.e]+),([-+\d.e]+)\) "
    r"w\(([-+\d.e]+),([-+\d.e]+),([-+\d.e]+)\)"
    r"(?: mi\(([-+\d.e]+),([-+\d.e]+)\))?"
    r"(?: sl(\d))?"
    r"(?: c\(([-+\d.e]+),([-+\d.e]+),([-+\d.e]+)\))?"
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
    g = [float(x) if x is not None else 0.0 for x in m.groups()]
    rid = int(g[2])
    # Формат: ... mi(im,ii) slX c(x,y,z) — обязательные поля с этой правки.
    sl = int(g[18])
    c = [g[19], g[20], g[21]] if len(g) > 21 else [0.0, 0.0, 0.0]
    cur[1][rid] = dict(
        slot=int(g[0]), kind=int(g[1]),
        p=[g[3], g[4], g[5]], q=[g[6], g[7], g[8], g[9]],
        v=[g[10], g[11], g[12]], w=[g[13], g[14], g[15]],
        im=g[16] if len(g) > 16 else 0.0, ii=g[17] if len(g) > 17 else 0.0,
        c=c, sl=sl,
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
slow_prev = {}
push_max, push_run = 0.0, 0.0
push_rest, push_rest_tick = 0.0, None
impact_w, impact_e = 0, 0
for tick, bodies in ticks:
    for rid, b in bodies.items():
        pb = prev.get(rid)
        c = b["c"]
        cmag = norm(c)
        push_max = max(push_max, cmag)
        push_run = max(push_run, cmag)
        if pb is not None:
            dp = [b["p"][k] - pb["p"][k] for k in range(3)]
            step = norm(dp)
            sp, sp0 = norm(b["v"]), norm(pb["v"])
            wm, wm0 = norm(b["w"]), norm(pb["w"])
            # Ожидаемое движение: скорость (средняя до/после) плюс сдвиг
            # коррекции. Всё, что сверх, — телепорт физики.
            va = [(b["v"][k] + pb["v"][k]) * 0.5 for k in range(3)]
            resid = [dp[k] - c[k] - va[k] * dt for k in range(3)]
            allowed = 2.0 * max(sp, sp0) * dt
            # Спящее тело проход сна обнуляет скорость В КОНЦЕ такта: по логу
            # его шаг не отличить от телепорта. Такие пары считаем PUSH-ом.
            asleep = b.get("sl", 0) or pb.get("sl", 0)
            if not asleep and norm(resid) > allowed + 0.01:
                worst.append((norm(resid) / max(allowed, 1e-9), tick, rid,
                              b["slot"], b["kind"], norm(resid), sp, sp0,
                              wm, wm0, cmag))
            # Скачки |w| и рост энергии на СТОЛКНОВЕНИИ — не аномалия позы:
            # удар 26–60 м/с честно раскручивает осколок и передаёт ему
            # энергию. Аномалия — когда это происходит у медленного тела
            # (дрожание/раскачка на контакте). Ударные случаи считаем отдельно.
            fast = max(sp, sp0) > 1.0
            if wm - wm0 > 20.0:
                if max(sp, sp0) < 2.0:
                    jumps.append((wm - wm0, tick, rid, b["slot"], b["kind"],
                                  wm0, wm, sp0, sp))
                else:
                    impact_w += 1
            e1, e0 = energy(b), energy(pb)
            if e0 > 1.0 and e1 > e0 * 1.02 + 1e-3 and fast:
                impact_e += 1
            # «дыхание»: тело в покое, а коррекция его двигает.
            if max(sp, sp0) < 0.02 and cmag > push_rest:
                push_rest = cmag
                push_rest_tick = tick
    # ЭНЕРГИЯ — ПО «МЕДЛЕННОЙ» ЧАСТИ МИРА, а не по сумме всех тел.
    #
    # Почему не по всем: удар ЧЕСТНО передаёт энергию (снаряд 8 кг на 26 м/с —
    # это кДж), а раскол РОЖДАЕТ тела с начальной скоростью, то есть в такте
    # появляется энергия, которой в прошлом такте не было вовсе (замер
    # батареи: E 9.6 -> 3823 Дж за такт — это спавн осколков, а не солвер).
    # Считать это «ростом мира» — значит требовать невозможного.
    #
    # Аномалия депенетрации/солвера — рост у тел, которые в ОБОИХ тактах
    # В ПОКОЕ (|v| ≤ 2 см/с — тот же порог, что у `push` в покое): позиционная
    # коррекция скорость не меняет, а кламп только снимает сближение, поэтому
    # энергия покоящейся части мира обязана стоять (допуск 2 %).
    #
    # Порог именно «покой», а не «медленно»: тело, падающее со скоростью
    # 0.2–0.9 м/с, ЧЕСТНО набирает кинетическую энергию из потенциальной
    # (гравитация), и прежний порог 1 м/с давал 90–120 «ростов» за прогон на
    # ровном месте. Замер: при 1.0 — 133 события, при 0.3 — 118, при 0.05 — 10,
    # при 0.02 — 1.
    slow_now = {
        rid: energy(b)
        for rid, b in bodies.items()
        if norm(b["v"]) <= 0.02 and norm(b["w"]) <= 5.0
    }
    common = set(slow_now) & set(slow_prev)
    e_now = sum(slow_now[i] for i in common)
    e_was = sum(slow_prev[i] for i in common)
    if e_was > 1.0 and e_now > e_was * 1.02 + 1e-3:
        grow.append((e_now / e_was, tick, 0, 0, 0, e_was, e_now))
    slow_prev = slow_now
    prev = bodies

worst.sort(reverse=True)
jumps.sort(reverse=True)
grow.sort(reverse=True)

n_anom = len(worst) + len(jumps) + len(grow)
print(f"\nАНОМАЛИЙ {n_anom}: телепорты {len(worst)}, скачки |w| {len(jumps)}, "
      f"рост энергии {len(grow)}")
print(f"УДАРНЫЕ (не аномалии): скачков |w| {impact_w}, рост энергии {impact_e}")
print(f"PUSH: макс за такт {push_max * 1000:.2f} мм · макс за прогон "
      f"{push_run * 1000:.2f} мм · в покое {push_rest * 1000:.3f} мм"
      f"{'' if push_rest_tick is None else f' (такт {push_rest_tick})'}")

print(f"\nТЕЛЕПОРТЫ (|Δp−c−v·dt| > 2|v|dt+1см): {len(worst)}")
hdr = (f"{'ratio':>6} {'tick':>5} {'id':>5} {'slot':>4} {'k':>2} {'resid':>7}"
       f" {'|v|':>7} {'|v|pre':>7} {'|w|':>7} {'|w|pre':>7} {'|c|':>7}")
print(hdr)
for r in worst[:20]:
    print(f"{r[0]:6.2f} {r[1]:5d} {r[2]:5d} {r[3]:4d} {r[4]:2d} {r[5]:7.3f}"
          f" {r[6]:7.2f} {r[7]:7.2f} {r[8]:7.1f} {r[9]:7.1f} {r[10]:7.3f}")

print(f"\nСКАЧКИ |w| (>20 1/с за такт): {len(jumps)}")
print(f"{'d|w|':>7} {'tick':>5} {'id':>5} {'slot':>4} {'k':>2} {'|w|pre':>7}"
      f" {'|w|':>7} {'|v|pre':>7} {'|v|':>7} {'w*r/v':>7}")
for j in jumps[:20]:
    ratio = f"{j[6] * 0.14 / j[8]:7.3f}" if j[8] > 1e-6 else "      -"
    print(f"{j[0]:7.1f} {j[1]:5d} {j[2]:5d} {j[3]:4d} {j[4]:2d} {j[5]:7.1f}"
          f" {j[6]:7.1f} {j[7]:7.2f} {j[8]:7.2f} {ratio}")

print(f"\nРОСТ СУММАРНОЙ ЭНЕРГИИ МИРА > 2 % (E>1 Дж): {len(grow)}")
for g in grow[:15]:
    print(f"  x{g[0]:6.2f} tick {g[1]:5d}  E {g[5]:9.1f} -> {g[6]:9.1f}")

if jumps:
    _, jt, ji, *_ = jumps[0]
    print(f"\nПРОФИЛЬ id {ji} вокруг такта {jt}:")
    print(f"{'tick':>5} {'p':>27} {'|dp|':>7} {'|c|':>7} {'|v|':>7} {'|w|':>7} {'E':>9}")
    pp = None
    for tick, bodies in ticks:
        if ji in bodies and abs(tick - jt) <= 8:
            b = bodies[ji]
            st = norm([b["p"][k] - pp[k] for k in range(3)]) if pp else 0.0
            print(f"{tick:5d} ({b['p'][0]:8.3f},{b['p'][1]:7.3f},{b['p'][2]:7.3f})"
                  f" {st:7.3f} {norm(b['c']):7.3f} {norm(b['v']):7.2f} {norm(b['w']):7.1f}"
                  f" {energy(b):9.1f}")
            pp = b["p"]
