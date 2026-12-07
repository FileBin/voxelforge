#!/usr/bin/env python3
"""Конвертер `cargo clippy --message-format=json` → внешние замечания SonarQube.

Зачем: в бесплатном SonarQube (Community) анализатора Rust НЕТ — он не умеет
читать `.rs` и присылает по ним пустоту. Зато Sonar умеет принимать «внешние
замечания» в своём generic-формате (`sonar.externalIssuesReportPaths`), и тогда
находки clippy появляются в интерфейсе как обычные issues: с файлом, строкой,
правилом и severity.

Запуск:
    cargo clippy --all-targets --message-format=json > clippy.json
    scripts/clippy-to-sonar.py clippy.json > clippy-sonar.json
    # сонар-сканер подхватит, если в sonar-project.properties есть
    # sonar.externalIssuesReportPaths=clippy-sonar.json

Severity: clippy делит замечания на `error` (deny-lints) и `warning`.
В Sonar переводим: error → CRITICAL, warning → MAJOR. Всё остальное — MINOR,
чтобы не завышать важность стилистических правил.
"""
import json
import sys
from pathlib import Path

# Стилистические линты, которые в Sonar логично держать «мелочью».
MINOR = {
    "clippy::needless_return", "clippy::redundant_field_names", "clippy::len_zero",
    "clippy::single_char_pattern", "clippy::uninlined_format_args",
    "clippy::redundant_closure", "clippy::manual_range_contains",
    "clippy::needless_borrow", "clippy::explicit_iter_loop",
}


def main() -> int:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "clippy.json")
    issues = []
    seen = set()
    with src.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("reason") != "compiler-message":
                continue
            inner = msg.get("message") or {}
            code = (inner.get("code") or {})
            rule = code.get("code") or ""
            if not rule:
                continue  # rustc без кода правила — в Sonar нечего показать
            level = inner.get("level") or "warning"
            if level not in ("warning", "error"):
                continue
            spans = inner.get("spans") or []
            if not spans:
                continue
            span = spans[0]
            fp = span.get("file_name") or ""
            line_no = span.get("line_start") or 0
            if not fp or not line_no:
                continue
            key = (fp, line_no, rule)
            if key in seen:
                continue
            seen.add(key)
            sev = "CRITICAL" if level == "error" else (
                "MINOR" if rule in MINOR else "MAJOR")
            issues.append({
                "engineId": "clippy",
                "ruleId": rule,
                "severity": sev,
                "type": "CODE_SMELL",
                "primaryLocation": {
                    "message": inner.get("message", ""),
                    "filePath": fp,
                    "textRange": {"startLine": line_no, "endLine": line_no},
                },
            })
    json.dump({"issues": issues}, sys.stdout, ensure_ascii=False, indent=1)
    print(f"\n# замечаний: {len(issues)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
