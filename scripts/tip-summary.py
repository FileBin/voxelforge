#!/usr/bin/env python3
"""Сводка оракула «остриё»: один файл строк на прогон, сравнимый до/после.

    scripts/tip-summary.py logs/base > logs/base/summary.txt
    diff <(...) <(...)  — или сразу `scripts/tip-summary.py --diff A B`
"""
import os
import re
import sys

KEYS = ("ИТОГ", "кладка", "плита", "проник", "ниже пола", "макс", "удар")


def lines(d):
    out = []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".log"):
            continue
        tag = f[:-4]
        with open(os.path.join(d, f), encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                ln = ln.rstrip()
                if not any(k in ln for k in KEYS):
                    continue
                if ln.lstrip().startswith("такт") and "ИТОГ" not in ln:
                    continue
                out.append(f"{tag:16s} {ln.strip()}")
    return out


def num(line):
    return line.split(" ", 1)[1] if " " in line else line


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--diff":
        a, b = sys.argv[2], sys.argv[3]
        da = {num(x): x for x in lines(a)}
        db = {num(x): x for x in lines(b)}
        for k in da:
            if k not in db:
                print("ТОЛЬКО В A:", da[k])
            elif da[k] != db[k]:
                print("-A", da[k])
                print("+B", db[k])
        for k in db:
            if k not in da:
                print("ТОЛЬКО В B:", db[k])
    else:
        print("\n".join(lines(sys.argv[1])))
