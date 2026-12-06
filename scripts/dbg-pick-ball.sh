#!/usr/bin/env bash
# ВЫБОР ШАРА МЫШЬЮ БЕЗ МЫШИ.
#
# Владелец: «шары не выбираются, хотя кубы/осколки — да». Мышью в headless не
# кликнуть, поэтому здесь тот же путь события подменяется переменными:
#
#   VF_PICK_SCAN="x0,y0,x1,y1,шаг[,кадр]" — перебор лучей по сетке пикселей
#                                            (кадр 3 = нажатие синтетического
#                                            клика VF_PICK_AT);
#   VF_PICK_AT="x,y" + VF_PICK_HOLD=N      — клик с зажатием в N кадров
#                                            (человеческий клик — 100–250 мс,
#                                            шар за них успевает уехать).
#
# Проверяется три вещи:
#   1) шар ЛОВИТСЯ хоть где-то в своей проекции (перебор сетки, id из лога поз
#      по `k2` — это вид «снаряд»);
#   2) клик в центр его экранной области даёт `sel <id шара>`, а не плиту;
#   3) то же при зажатии в 12 кадров: выбор решается по позе НАЖАТИЯ.
#
#   scripts/dbg-pick-ball.sh
# Выход: 0 — шар выбирается; 5 — не выбирается ни на одном пикселе.
set -u
cd "$(dirname "$0")/.." || exit 2

# sway живёт только в headless-девшелле — перезапуститься в нём, если его нет.
if ! command -v sway >/dev/null 2>&1; then
    exec nix develop .#headless --command bash "$0" "$@"
fi

BIN="${PICK_BIN:-./target/release/voxelforge-live}"
[ -x "$BIN" ] || { echo "нет бинаря $BIN (cargo build --release --features live)" >&2; exit 2; }

export VF_SHADERS="${VF_SHADERS:-}"
if [ ! -f "$VF_SHADERS/static_clamp.spv" ]; then
    VF_SHADERS=$(nix build .#spirv --print-out-paths --no-link 2>/dev/null | tail -1)
    export VF_SHADERS
fi

WORK="$(mktemp -d)"
# Шар не должен ни расколоть плиту, ни улететь: гравитация выключена, скорость
# маленькая, выстрел — вбок от оси взгляда (иначе шар висит в центре экрана и
# «попадание» ничего не доказывает).
export VF_GRAVITY=0 VF_FRACTURE=0 VF_BULLET_SPEED=3 VF_SHOT_TARGET="0,0.6,-3"
export VF_DBG=1
FRAMES="${PICK_FRAMES:-22}"
SHOT_FRAME="${PICK_SHOT_FRAME:-2}"

run() { # $1 = файл лога; дальше — env
    local out="$1"; shift
    env "$@" VF_POSE_LOG="$WORK/pose.log" \
        HEADLESS_CPUS="${PICK_CPUS:-0-7}" HEADLESS_SECONDS="${PICK_SECONDS:-300}" \
        HEADLESS_EXTRA="--shots $SHOT_FRAME" \
        bash scripts/headless-run.sh "$BIN" "$FRAMES" 0 >"$out" 2>&1
}

echo "== шар: перебор пикселей вокруг его проекции"
run "$WORK/scan.out" VF_PICK_SCAN="0,0,1275,692,8,3"
LOG_DIR=$(sed -n 's/^LOG_DIR=//p' "$WORK/scan.out" | tail -1)
LOG="$LOG_DIR/live.log"
[ -f "$LOG" ] || { echo "нет лога приложения: $LOG" >&2; exit 3; }

BALL=$(python3 - "$WORK/pose.log" <<'PY'
import re, sys
# id шара — из лога поз: `k2` это Kind::Bullet (снаряд-шар).
ball = None
for line in open(sys.argv[1], errors="ignore"):
    m = re.search(r"k2 id(\d+)", line)
    if m:
        ball = m.group(1)
print(ball or "")
PY
)
[ -n "$BALL" ] || { echo "в логе поз нет шара (k2) — выстрел не состоялся" >&2; exit 4; }
echo "id шара: $BALL"

SCAN=$(python3 - "$LOG" <<'PY'
import re, sys
ids = {}
for line in open(sys.argv[1], errors="ignore"):
    if "[pick] scan" in line and " x" in line:
        for m in re.finditer(r"(\d+):(\d+) x(\d+)\.\.(\d+) y(\d+)\.\.(\d+)", line):
            # группа: id, счётчик, x0, x1, y0, y1 → храним x0,y0,x1,y1
            ids[int(m.group(1))] = (int(m.group(3)), int(m.group(5)), int(m.group(4)), int(m.group(6)))
print(" ".join(f"{k}:{v[0]},{v[1]},{v[2]},{v[3]}" for k, v in ids.items()))
PY
)
echo "попадания по сетке: $SCAN"

# Bbox шара из строки попаданий + центр его проекции. Пусто — шар не пойман.
read -r HAVE_BALL CX CY < <(python3 - "$SCAN" "$BALL" <<'PY'
import sys
scan, ball = sys.argv[1].split(), sys.argv[2]
for item in scan:
    i, box = item.split(":")
    if i != ball:
        continue
    x0, y0, x1, y1 = map(int, box.split(","))
    print("1", (x0 + x1) // 2, (y0 + y1) // 2)
    break
else:
    print("0 0 0")
PY
)
if [ "${HAVE_BALL:-0}" != "1" ]; then
    echo "ПРОВАЛ: шар $BALL не пойман ни на одном пикселе своей проекции" >&2
    echo "лог: $LOG" >&2
    exit 5
fi
echo "центр проекции шара: ($CX,$CY)"

echo "== шар: клик в центр его проекции (короткое зажатие)"
run "$WORK/pick.out" VF_PICK_AT="$CX,$CY"
LOG_DIR=$(sed -n 's/^LOG_DIR=//p' "$WORK/pick.out" | tail -1)
if ! grep -q "\[pick\] sel $BALL" "$LOG_DIR/live.log"; then
    echo "ПРОВАЛ: клик в ($CX,$CY) не выбрал шар $BALL" >&2
    sed -n '/\[pick\]/p' "$LOG_DIR/live.log" >&2
    exit 5
fi
sed -n '/\[pick\]/p' "$LOG_DIR/live.log"

echo "== шар: клик с зажатием 12 кадров (человеческие ~150 мс)"
# Для этой проверки нужен пиксель, где шар БЫЛ В НАЖАТИЕ и где его УЖЕ НЕТ в
# отпускание: только так видно, что выбор решается по позе нажатия.
run "$WORK/scan_hold.out" VF_PICK_SCAN="0,0,1275,692,8,15"
LOG_DIR=$(sed -n 's/^LOG_DIR=//p' "$WORK/scan_hold.out" | tail -1)
SCAN_LATE=$(python3 - "$LOG_DIR/live.log" "$BALL" <<'PY'
import re, sys
ids = {}
for line in open(sys.argv[1], errors="ignore"):
    if "[pick] scan" in line and " x" in line:
        for m in re.finditer(r"(\d+):(\d+) x(\d+)\.\.(\d+) y(\d+)\.\.(\d+)", line):
            ids[int(m.group(1))] = (int(m.group(3)), int(m.group(5)), int(m.group(4)), int(m.group(6)))
b = ids.get(int(sys.argv[2]))
print(" ".join(map(str, b)) if b else "")
PY
)
echo "в отпускание шар: ${SCAN_LATE:-нет (уехал/скрыт)}"
# Пиксель нажатия — ИЗВЕСТНОЕ попадание в шар на кадре нажатия (строки
# `[pick] scan hit`), максимально далёкое от того места, где шар в отпускание:
# тогда «попал» может означать только выбор по позе НАЖАТИЯ.
HITS=$(python3 - "$LOG" "$BALL" <<'PY'
import re, sys
pts = []
for line in open(sys.argv[1], errors="ignore"):
    m = re.match(r"\[pick\] scan hit \((\d+),(\d+)\) → (\d+)", line.strip())
    if m and m.group(3) == sys.argv[2]:
        pts.append((int(m.group(1)), int(m.group(2))))
print(" ".join(f"{x},{y}" for x, y in pts))
PY
)
read -r HX HY < <(python3 - "$HITS" "$SCAN_LATE" <<'PY'
import sys
pts = [tuple(map(int, p.split(","))) for p in sys.argv[1].split()]
late = sys.argv[2]
if not pts:
    print(0, 0)
    raise SystemExit
if not late.strip():
    print(*pts[0])
    raise SystemExit
lb = tuple(map(int, late.split()))
cx, cy = (lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2
pts.sort(key=lambda p: -(abs(p[0] - cx) + abs(p[1] - cy)))
print(*pts[0])
PY
)
echo "пиксель нажатия: ($HX,$HY) — шар там был, в отпускание его уже нет"
if [ "${HX:-0}" = "0" ] && [ "${HY:-0}" = "0" ]; then
    echo "ПРОВАЛ: не нашлось известного попадания в шар на кадре нажатия" >&2
    exit 5
fi
run "$WORK/hold.out" VF_PICK_AT="$HX,$HY" VF_PICK_HOLD=12
LOG_DIR=$(sed -n 's/^LOG_DIR=//p' "$WORK/hold.out" | tail -1)
if ! grep -q "\[pick\] sel $BALL" "$LOG_DIR/live.log"; then
    echo "ПРОВАЛ: при зажатии клик не выбрал шар $BALL (выбор по позе отпускания?)" >&2
    sed -n '/\[pick\]/p' "$LOG_DIR/live.log" >&2
    exit 5
fi
sed -n '/\[pick\]/p' "$LOG_DIR/live.log"

echo "PICK BALL ok: id $BALL · сетка ловит · клик и зажатие выбирают его"
