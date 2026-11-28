import sys, re
t = open(sys.argv[1], errors="replace").read()
for pat in ["отброшено треугольников", "диспатч обрезан", "поле SDF: НЕТ", "DIAG shatter", "[ccd]"]:
    hits = [l for l in t.splitlines() if pat in l]
    print(f"{pat}: {len(hits)}", hits[:3])
print([l for l in t.splitlines() if l.startswith("[live] конец")])
