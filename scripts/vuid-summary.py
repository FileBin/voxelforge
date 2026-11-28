#!/usr/bin/env python3
"""Сводка по ошибкам слоя валидации из лога прогона: счётчики по типам.

    scripts/vuid-summary.py <log> [<log> ...]

Печатает по каждому файлу:
  - всего строк [vuid] error / warn;
  - таблицу «тип → сколько раз» (VUID-…, SYNC-HAZARD-…, WARNING-…);
  - для sync-валидации отдельно видно, работала ли она (строки SYNC-HAZARD
    бывают только когда включена фича SYNCHRONIZATION_VALIDATION).

Зачем отдельный скрипт: в логе прогона десятки тысяч строк, а решение
принимается по числам «было N, стало 0» — их и печатаем.
"""
import re
import sys
from collections import Counter

ERR = re.compile(r"^\[vuid\] error .*?((?:VUID|SYNC-HAZARD|WARNING)-[A-Za-z0-9_-]+)")
WARN = re.compile(r"^\[vuid\] warn .*?((?:VUID|SYNC-HAZARD|WARNING)-[A-Za-z0-9_-]+)")
NATIVE = re.compile(r"Validation Error: \[ (VUID-[A-Za-z0-9_-]+|SYNC-HAZARD-[A-Z0-9-]+) \]")


def scan(path):
    errors, warns = Counter(), Counter()
    n_err = n_warn = 0
    sync_on = False
    implicit = 0
    for line in open(path, errors="replace"):
        if "синхронная валидация включена" in line:
            sync_on = True
        m = NATIVE.search(line)
        if m:
            n_err += 1
            errors[m.group(1)] += 1
            continue
        m = ERR.match(line)
        if m:
            n_err += 1
            errors[m.group(1)] += 1
            continue
        m = WARN.match(line)
        if m:
            n_warn += 1
            warns[m.group(1)] += 1
            continue
        # Слой может писать без префикса (свой sink): считаем такие же коды.
        m = re.search(r"VUID-([A-Za-z0-9_-]+)|SYNC-HAZARD-([A-Z0-9-]+)", line)
        if m and ("Validation Error" in line or "Validation Warning" in line):
            n_err += 1
            errors[m.group(0)] += 1
            implicit += 1
    return errors, warns, n_err, n_warn, sync_on


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    for path in argv[1:]:
        errors, warns, n_err, n_warn, sync_on = scan(path)
        print(f"== {path}")
        print(f"sync-валидация: {'ВКЛЮЧЕНА' if sync_on else 'НЕ ВКЛЮЧЕНА (hazard-ов не будет)'}")
        print(f"ошибок: {n_err}, предупреждений: {n_warn}")
        if errors:
            print("  по типам (ошибки):")
            for k, v in errors.most_common():
                print(f"    {v:6d}  {k}")
        if warns:
            print("  по типам (предупреждения):")
            for k, v in warns.most_common():
                print(f"    {v:6d}  {k}")
        if not errors and not warns:
            print("  чисто")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
