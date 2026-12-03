#!/usr/bin/env bash
# Выбор модели для субагентов: локальная qwen3.8-flash-next или deepseek-flash.
#
#   scripts/agent-model.sh check    — что сейчас в конфиге и отвечает ли сервер
#   scripts/agent-model.sh local    — поставить местную (Nn.home / qwen3.8-flash-next)
#   scripts/agent-model.sh flash    — поставить deepseek-flash (резерв)
#   scripts/agent-model.sh auto     — местная, если сервер жив, иначе flash
#
# Правило владельца: субагенты — на местной модели; если она не работает,
# её ОБЯЗАТЕЛЬНО проверить (check), и только потом уходить на deepseek-flash.
set -u
CFG="${HERMES_CONFIG:-$HOME/.hermes/config.yaml}"
URL="${VF_LLM_URL:-http://nn.home/v1/models}"

up() { curl -sS --max-time 6 -o /dev/null -w "%{http_code}" "$URL" 2>/dev/null | grep -q 200; }

current() {
    awk '/^delegation:/{f=1;next} f&&/^[a-z_]+:/{exit} f&&/provider:/{print "provider: "$2} f&&/model:/{print "model: "$2}' "$CFG" 2>/dev/null | tr '\n' ' '
}

set_model() {
    local prov="$1" model="$2"
    python3 - "$CFG" "$prov" "$model" <<'PY'
import sys
cfg, prov, model = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(cfg).read()
import re
m = re.search(r"delegation:\n(?:  .*\n)+", s)
if not m:
    sys.exit("нет блока delegation в " + cfg)
lines = [ln for ln in m.group(0).splitlines()[1:] if ln.strip()]
# прочие ключи блока сохраняем (reasoning_effort и др.), меняем только два
lines = [ln for ln in lines if not re.match(r"\s*(provider|model):", ln)]
lines = [f"  provider: {prov}", f"  model: {model}"] + lines
# qwen принимает только xhigh/medium/low: «high» по умолчанию даёт HTTP 400.
# Резерв (deepseek) на «xhigh» может ответить 400 — ему ставим medium.
want = "xhigh" if prov == "Nn.home" else "medium"
lines = [ln for ln in lines if not ln.strip().startswith("reasoning_effort:")]
lines.append(f"  reasoning_effort: {want}")
s = s[: m.start()] + "delegation:\n" + "\n".join(lines) + "\n" + s[m.end():]
open(cfg, "w").write(s)
print(f"delegation → {prov} / {model}")
PY
}

case "${1:-check}" in
    check)
        printf 'конфиг: %s\n' "$(current)"
        if up; then echo "сервер $URL: отвечает"; else echo "сервер $URL: НЕ отвечает"; fi
        ;;
    local) set_model "Nn.home" "qwen3.8-flash-next" ;;
    flash) set_model "deepseek" "deepseek-flash" ;;
    auto)
        if up; then
            set_model "Nn.home" "qwen3.8-flash-next"
            echo "сервер жив → местная модель"
        else
            echo "сервер $URL не отвечает — проверено, уходим на резерв"
            set_model "deepseek" "deepseek-flash"
        fi
        ;;
    *) echo "использование: $0 [check|local|flash|auto]"; exit 2 ;;
esac
