#!/usr/bin/env python3
"""Разбор лога кадра (`VF_FRAME_LOG=1`) — числами, без глаз.

    scripts/frame-jitter.py <live.log> [ещё.log ...]

Печатает по каждому логу:
  * кадров, fps по интервалам;
  * кадров, у которых банк поз переписали ПОД кадром (поколение выросло);
    из них НЕ упорядоченных ожиданием — это и есть «позы меняются внутри кадра»;
  * голод по образам (acquire дольше 5 мс) и максимум acquire;
  * пропуски ритма: интервал > 1.5× медианы, и «двойной» интервал (>1.6×);
  * повторы позы (тот же хэш, что у предыдущего кадра) и их серии;
  * связь длинных кадров с марчингом (кадр записал проходы мешей).

Строка лога: [frame] N mode=fifo bank=B value=V gen=a->b ordered=1
              prep fence acq rec sub pres ivl alpha hash tick march
"""
import re
import statistics
import sys

FIELDS = ("mode", "bank", "value", "gen", "ordered", "prep", "fence", "acq",
          "rec", "sub", "pres", "ivl", "alpha", "hash", "tick", "march", "id")


def parse(path):
    rows = []
    for line in open(path, errors="replace"):
        if not line.startswith("[frame]"):
            continue
        r = {"n": int(line.split()[1])}
        for k, v in re.findall(r"(\w+)=(\S+)", line):
            if k in FIELDS:
                r[k] = v
        if "gen" in r:
            a, b = r["gen"].split("->")
            r["gen_bind"], r["gen_submit"] = int(a), int(b)
        if "p" in r:
            r["p"] = tuple(float(v) for v in r["p"].split(","))
        for k in ("prep", "fence", "acq", "rec", "sub", "pres", "ivl", "alpha"):
            r[k] = float(r.get(k, 0.0))
        for k in ("bank", "value", "ordered", "tick", "march", "id"):
            r[k] = int(r.get(k, 0))
        rows.append(r)
    return rows


def pct(v, p):
    if not v:
        return 0.0
    s = sorted(v)
    return s[min(len(s) - 1, int(len(s) * p))]


def report(path):
    r = parse(path)
    print(f"== {path}")
    if not r:
        print("   нет строк [frame]")
        return
    print(f"   кадров {len(r)} · режим {r[0]['mode']}")
    ivl = [x["ivl"] for x in r[1:] if x["ivl"] > 0]
    med = statistics.median(ivl) if ivl else 0.0
    fps = 1000.0 / med if med else 0.0
    late = [x for x in ivl if x > 1.5 * med]
    double = [x for x in ivl if x > 1.6 * med]
    print(
        f"   интервал: медиана {med:.2f} мс ({fps:.1f} fps) · "
        f"p90 {pct(ivl, 0.9):.2f} · макс {max(ivl) if ivl else 0:.1f}"
    )
    print(f"   пропусков ритма (>1.5 медианы): {len(late)}; двойных (>1.6): {len(double)}")
    rew = [x for x in r if x.get("gen_submit", 0) != x.get("gen_bind", 0)]
    tear = [x for x in rew if x.get("ordered", 1) == 0]
    print(f"   банк переписан под кадром: {len(rew)}; НЕ упорядочено (гонка): {len(tear)}")
    starve = [x for x in r if x["acq"] > 5.0]
    print(
        f"   acquire > 5 мс: {len(starve)} · acquire медиана {pct([x['acq'] for x in r], 0.5):.2f}"
        f" макс {max((x['acq'] for x in r), default=0):.1f} мс"
    )
    print(
        f"   present: медиана {pct([x['pres'] for x in r], 0.5):.2f} · "
        f"макс {max((x['pres'] for x in r), default=0):.1f} мс"
    )
    same = sum(1 for i in range(1, len(r)) if r[i]["hash"] == r[i - 1]["hash"])
    runs, cur = [], 0
    for i in range(1, len(r)):
        if r[i]["hash"] == r[i - 1]["hash"]:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    print(
        f"   кадров с позой как у предыдущего: {same}"
        f" · серии {len(runs)}, макс {max(runs) if runs else 0}"
    )
    tick_d = [r[i]["tick"] - r[i - 1]["tick"] for i in range(1, len(r))]
    print(
        f"   публикаций на кадр: 0 — {tick_d.count(0)}, 1 — {tick_d.count(1)}, "
        f"2+ — {sum(1 for d in tick_d if d > 1)}"
    )
    m = [x["ivl"] for x in r if x["march"]]
    nm = [x["ivl"] for x in r if not x["march"]]
    print(
        f"   марчинг: кадров {len(m)} (интервал медиана {pct(m,0.5):.2f}, макс "
        f"{max(m) if m else 0:.1f}) · без марчинга {len(nm)} "
        f"(медиана {pct(nm,0.5):.2f}, макс {max(nm) if nm else 0:.1f})"
    )
    al = [x["alpha"] for x in r]
    print(
        f"   alpha: мин {min(al):.3f} макс {max(al):.3f} · "
        f"кадров на границе (<=0.001 или >=0.999): "
        f"{sum(1 for a in al if a <= 0.001 or a >= 0.999)}"
    )
    # Поза на экране: шаги самого быстрого тела между соседними кадрами.
    steps, rev, dbl, stall, prev = [], 0, 0, 0, None
    for x in r:
        if "p" not in x:
            continue
        cur = (x["id"], x["p"])
        if prev and prev[0] == cur[0]:
            d = [cur[1][i] - prev[1][i] for i in range(3)]
            l = sum(v * v for v in d) ** 0.5
            steps.append(l)
        prev = cur
    if steps:
        med_s = statistics.median(steps)
        for i in range(1, len(steps)):
            if steps[i] < 1e-5:
                continue
            if steps[i] > 1.6 * med_s:
                dbl += 1
            elif steps[i] < 0.4 * med_s and steps[i - 1] > 0.4 * med_s:
                stall += 1
        print(
            f"   шаг позы: медиана {med_s*1000:.1f} мм · p95 {pct(steps,0.95)*1000:.1f} · "
            f"двойных шагов (>1.6 медианы) {dbl} · провалов (<0.4) {stall}"
        )


if __name__ == "__main__":
    args = sys.argv[1:] or ["-"]
    for p in args:
        report(p)
