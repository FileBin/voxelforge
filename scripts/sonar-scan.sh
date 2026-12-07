#!/usr/bin/env bash
# АНАЛИЗ ПРОЕКТА СКАНОМ SONAR — без Докера, без облака.
#
# Сервер поднимается отдельно (Nix, данные в ./sonar-local/data):
#   nix run ./nix/sonar#server
#
# Токен берётся в интерфейсе сервера: My Account → Security → Generate Token.
# В репозиторий и в историю shell он не попадает — только через окружение:
#   export SONAR_HOST_URL=http://localhost:9000
#   export SONAR_TOKEN=…
#   scripts/sonar-scan.sh
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

: "${SONAR_HOST_URL:?задай SONAR_HOST_URL (например http://localhost:9000)}"
: "${SONAR_TOKEN:?задай SONAR_TOKEN (My Account → Security)}"

# Внешние замечания готовим только если в плагине Rust отключён свой clippy
# (иначе замечания задвоятся: их даст и плагин, и отчёт).
if [ "${SONAR_IMPORT_CLIPPY:-0}" = "1" ] && [ ! -f clippy-sonar.json ]; then
    echo "— clippy → clippy-sonar.json"
    cargo clippy --all-targets --message-format=json -j 2 2>/dev/null > clippy.json || true
    python3 scripts/clippy-to-sonar.py clippy.json > clippy-sonar.json || true
fi

exec nix run nixpkgs#sonar-scanner-cli -- \
    -Dsonar.host.url="$SONAR_HOST_URL" \
    -Dsonar.token="$SONAR_TOKEN"
