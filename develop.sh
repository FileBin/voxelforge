#!/usr/bin/env bash
# Открыть VS Code внутри пиннутого окружения (devShells.vscode во flake.nix).
# TMPDIR — отдельная папка на репозиторий: в общий /tmp редактор и расширения
# пишут кэш, который переживает перезапуск и мешает чистым прогонам.
set -euo pipefail

NAME=$(basename "$PWD")
TMPDIR="/tmp/code-$NAME"
mkdir -p "$TMPDIR"

exec nix develop ".#vscode" --command env TMPDIR="$TMPDIR" code .
