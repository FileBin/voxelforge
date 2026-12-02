#!/usr/bin/env python3
"""Задержка снаряда в ТАКТАХ: появился в логе поз vs поехал.

Ровно то, чем проверяют «пролаг»: мир заснул, выстрел пришёл — снаряд обязан
появиться и сдвинуться на СЛЕДУЮЩЕМ такте, а не дождаться следующего выстрела
и вылететь пачкой.

    scripts/pose-latency.py <лог поз VF_POSE_LOG> [скорость м/с = 26]

Формат блока пишет `Live::step` (`crates/world/src/live.rs`):

    T <такт>
      <слот> k<вид> id<id> p(x,y,z) q(..) v(..) w(..) mi(..) sl<0|1> c(..)

вид: 0=target, 1=shard, 2=bullet; `sl` — флаг сна с УСТРОЙСТВА.

Порог «сдвинулся» — любой честный сдвиг (0.05 м), а не полный путь такта: тело
приходит в мир событием состава внутри `Live::step`, то есть в середине такта, и
в такте рождения успевает проехать часть такта (на замере 0.94 м вместо 1.30).
Требовать в такте рождения полный путь — значит ловить ложную «задержку».

Код возврата: 0 — каждый снаряд поехал за ≤ 1 такт; 2 — есть снаряд, который не
поехал (или снарядов в логе нет вовсе, хотя они были: мир не шагал).
"""
import math
import re
import sys

LINE = re.compile(r"^\s+(\d+) k(\d+) id(\d+) p\((-?[\d.]+),(-?[\d.]+),(-?[\d.]+)\).*?sl(\d)")
TICK = re.compile(r"^T (\d+)")
BULLET = 2


def parse(path):
    ticks, cur = [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = TICK.match(line)
            if m:
                cur = {"tick": int(m.group(1)), "bodies": {}}
                ticks.append(cur)
                continue
            m = LINE.match(line)
            if m and cur is not None:
                cur["bodies"][int(m.group(1))] = (
                    int(m.group(2)),
                    (float(m.group(3)), float(m.group(4)), float(m.group(5))),
                    int(m.group(7)),
                )
    return [t for t in ticks if t["bodies"]]


def sleep_streaks(ticks):
    """Отрезки тактов подряд, где спят ВСЕ тела: [(первый, последний)]."""
    out, start, last = [], None, None
    for t in ticks:
        if all(b[2] == 1 for b in t["bodies"].values()):
            if start is None:
                start = t["tick"]
            last = t["tick"]
        elif start is not None:
            out.append((start, last))
            start = None
    if start is not None:
        out.append((start, last))
    return [(a, b) for a, b in out if b > a]


def bullets(ticks, eps=0.05):
    seen = {}
    for t in ticks:
        for slot, (kind, pos, _sl) in t["bodies"].items():
            if kind != BULLET:
                continue
            rec = seen.get(slot)
            if rec is None:
                seen[slot] = {
                    "born": t["tick"],
                    "p0": pos,
                    "moved": None,
                    "path": [],
                    "max_step": 0.0,
                    "prev": pos,
                }
                continue
            d = math.dist(pos, rec["p0"])
            rec["max_step"] = max(rec["max_step"], math.dist(pos, rec["prev"]))
            rec["prev"] = pos
            if len(rec["path"]) < 4:
                rec["path"].append((t["tick"], d))
            if rec["moved"] is None and d >= eps:
                rec["moved"] = t["tick"]
    for rec in seen.values():
        rec["delay"] = None if rec["moved"] is None else rec["moved"] - rec["born"]
    return seen


def main(path, speed=26.0, dt=0.05):
    ticks = parse(path)
    if not ticks:
        print(f"{path}: пустой лог — тактов не было вовсе")
        return 2
    nums = [t["tick"] for t in ticks]
    gaps = [(a, b) for a, b in zip(nums, nums[1:]) if b != a + 1]
    print(f"== {path}")
    print(
        f"   тактов в логе: {len(ticks)} · номера {nums[0]}…{nums[-1]} · "
        f"пропусков нумерации {len(gaps)}" + (f": {gaps[:3]}" if gaps else "")
    )
    streaks = sleep_streaks(ticks)
    if streaks:
        print(
            "   спят все: "
            + ", ".join(f"такты {a}…{b} ({b - a + 1})" for a, b in streaks[:6])
            + " — такт обязан идти и здесь"
        )
    else:
        print("   спят все: ни одного такого такта (сон не проверялся)")
    bs = bullets(ticks)
    if not bs:
        print("   снарядов в логе нет: выстрел такта не дождался")
        return 2
    bad = 0
    for slot, r in sorted(bs.items()):
        d = r["delay"]
        verdict = "НЕ ВЫСТРЕЛЕН" if d is None else ("OK" if d <= 1 else "ЗАДЕРЖКА")
        if verdict != "OK":
            bad += 1
        print(
            f"   снаряд слот {slot}: появился на такте {r['born']} · "
            + (
                f"сдвинулся на такте {r['moved']} → задержка {d} такт(а)"
                if d is not None
                else "поза не изменилась за прогон"
            )
            + f" · {verdict}"
            + "\n       путь от спавна: "
            + " · ".join(f"T{t}: {m:.2f} м" for t, m in r["path"])
            + f" · шаг за такт ≤ {r['max_step']:.2f} м (при {speed:.0f} м/с за такт "
            f"{speed * dt:.2f} м)"
        )
    print(f"ИТОГ: снарядов {len(bs)} · хуже нормы {bad}")
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(64)
    sys.exit(main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 26.0))
