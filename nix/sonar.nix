# SONARQUBE ДЛЯ VOXELFORGE — ЦЕЛИКОМ ЧЕРЕЗ NIX, БЕЗ ЛОКАЛЬНЫХ БИНАРНИКОВ.
#
# Здесь НЕТ ни одного файла в репозитории: и сервер, и плагин Rust тянутся
# из сети по URL и складываются в /nix/store. В дереве проекта остаётся только
# рабочий каталог ./sonar-local/ (он в .gitignore).
#
# ЗАПУСК:
#   nix run .#sonar-server              # http://localhost:9000 (admin/admin)
#   scripts/sonar-scan.sh               # анализ (SONAR_HOST_URL/SONAR_TOKEN)
#
# ПОЧЕМУ ТАКАЯ ОБЁРТКА — это цена «read-only /nix/store без Docker'а»:
# 1) SonarQube пишет в data/temp/logs и в <home>/extensions/{plugins,downloads},
#    <home>/web/deploy — значит <home> не может быть в /nix/store.
# 2) Симлинки не спасают: и Java (home берётся из расположения jar), и
#    Elasticsearch (политика entitlement проверяет КАНОНИЧЕСКИЕ пути модулей)
#    разрешают симлинки в /nix/store — сервер падает то на «Fail to create
#    <nix>/extensions/downloads», то на NotEntitledException. Hardlink тоже не
#    вариант: /nix — отдельный mount, ln даёт EXDEV. Поэтому <home> один раз
#    копируется в ./sonar-local/instance-<ключ>/ (~945 МБ, в git не попадает) и
#    лежит там как обычное дерево. Ключ в имени — хеш сборок сервера и плагина;
#    устаревшие копии обёртка удаляет сама.
# 3) sonar.sh НЕ понимает -D в аргументах (аргумент — start|stop|status), зато
#    подставляет SONAR_APP_JAVA_OPTS в командную строку JVM, берёт java из
#    SONAR_JAVA_PATH и кладёт pid в PIDDIR. Пути задаём через SONAR_APP_JAVA_OPTS.
#    wrapProgram не используем: он оставляет .sonar.sh-wrapped в /nix/store и
#    exec'ит его по абсолютному пути — home вернулся бы туда же.
{ lib, stdenv, fetchurl, jre_headless, procps, gnused, gnugrep, unzip, writeShellScriptBin }:

let
  # Версия и URL — со страницы https://www.sonarsource.com/products/sonarqube/downloads/
  # (ZIP Community Build). Проверено 2026-12-07: это актуальный Community Build.
  sonarVersion = "26.11.0.134175";
  sonarUrl = "https://binaries.sonarsource.com/Distribution/sonarqube/sonarqube-${sonarVersion}.zip";

  # Community-плагин Rust. В Community Build 26.11 анализатор Rust НЕ в
  # поставке (в lib/extensions есть csharp/java/js/go/kotlin/…, rust — нет),
  # ставится вручную: https://github.com/SonarQubeCommunity/sonar-rust/releases
  # Тег без ведущей «v»; рядом лежит <jar>.sha256 — хеш ниже ему равен.
  rustPluginVersion = "1.8.1.3395";
  rustPluginUrl = "https://github.com/SonarQubeCommunity/sonar-rust/releases/download/${rustPluginVersion}/sonar-rust-plugin-${rustPluginVersion}.jar";

  sonarqube = stdenv.mkDerivation {
    pname = "sonarqube-community";
    version = sonarVersion;
    src = fetchurl {
      url = sonarUrl;
      # sha256 от скачанного ZIP с binaries.sonarsource.com.
      hash = "sha256-vBi/D5+u1tJ8lmiomrhshLIu3syxBQ++u50yO9UG59w=";
    };
    nativeBuildInputs = [ unzip gnused gnugrep ];

    # sonar.sh ищет ps ЖЁСТКО по /usr/bin/ps и /bin/ps (PATH не смотрит) —
    # без FHS обоих нет, и скрипт умирает «Unable to locate 'ps'».
    patchPhase = ''
      runHook prePatch
      sed -i 's@^PSEXE="/usr/bin/ps"$@PSEXE="$(command -v ps || echo /usr/bin/ps)"@' \
        bin/linux-x86-64/sonar.sh
      grep -q 'command -v ps' bin/linux-x86-64/sonar.sh || {
        echo "патч sonar.sh не применился"; exit 1; }
      runHook postPatch
    '';
    dontConfigure = true;
    dontBuild = true;
    installPhase = ''
      runHook preInstall
      mkdir -p $out/share
      # unpackPhase уже зашёл в sonarqube-<ver>/ (sourceRoot), поэтому дерево
      # берём из текущей директории, а не по глобу sonarqube-*.
      cp -r . "$out/share/sonarqube"
      runHook postInstall
    '';
  };

  rustPlugin = fetchurl {
    url = rustPluginUrl;
    # Равен sonar-rust-plugin-1.8.1.3395.jar.sha256 из релиза.
    hash = "sha256-KpDbNRXkoWjVnUCxOvSdKnlpxXzOtKDGlCNAbqm9jnU=";
  };

  # Ключ рабочего каталога: меняется вместе со сборками сервера и плагина.
  instanceKey = builtins.substring 0 12
    (builtins.hashString "sha256" "${sonarqube}\n${rustPlugin}");

  # Запуск: копия home в каталоге данных + плагин Rust в extensions/plugins.
  withPlugin = writeShellScriptBin "sonarqube-with-rust" ''
    # shellcheck disable=SC2039,SC3040,SC3044
    set -eu

    home=${sonarqube}/share/sonarqube
    plugin=${rustPlugin}
    data="''${SONAR_DATA_DIR:-$PWD/sonar-local}"
    inst="$data/instance-${instanceKey}"

    export SONAR_JAVA_PATH=${jre_headless}/bin/java
    # ps и grep нужны самому sonar.sh (он стартует раньше любой обёртки).
    export PATH="${lib.makeBinPath [ procps gnugrep ]}:$PATH"

    if [ ! -d "$inst" ]; then
      # Собираем в ./sonar-local/, потом один rename: каталог либо полный,
      # либо его нет (оборванный запуск не оставляет половину дерева).
      mkdir -p "$data"
      # ubit: после неудачной сборки файлы/каталоги могут остаться 0444/0555.
      chmod -R u+w "$inst" "$inst.tmp" 2>/dev/null || true
      rm -rf "$inst.tmp" "$inst"
      cp -a "$home" "$inst.tmp"
      # /nix/store файлы — 0444, owner-writable только нам: без chmod
      # сервер не сможет положить плагин в extensions/plugins.
      chmod -R u+w "$inst.tmp"
      mv "$inst.tmp" "$inst"
      # Устаревшие копии других сборок — долой, по гигабайту не копим.
      for old in "$data"/instance-*; do
        [ -d "$old" ] || continue
        [ "$old" = "$inst" ] || rm -rf "$old"
      done
    fi

    # Плагин Rust (в поставки Community Build его нет).
    mkdir -p "$inst/extensions/plugins"
    cp -f "$plugin" "$inst/extensions/plugins/sonar-rust-plugin-${rustPluginVersion}.jar"

    mkdir -p "$data" "$data/temp" "$data/logs"
    export PIDDIR="$data/temp"
    export SONAR_APP_JAVA_OPTS="''${SONAR_APP_JAVA_OPTS:-} \
      -Dsonar.path.home=$inst \
      -Dsonar.path.data=$data/data \
      -Dsonar.path.temp=$data/temp \
      -Dsonar.path.logs=$data/logs \
      -Dsonar.search.port=''${SONAR_SEARCH_PORT:-0} \
      -Dsonar.web.port=''${SONAR_WEB_PORT:-9000} \
      -Dsonar.telemetry.enable=false"

    cd "$inst/bin/linux-x86-64"
    # По умолчанию console: сервер в текущем терминале, Ctrl-C его гасит.
    exec ./sonar.sh "''${1:-console}"
  '';
in
{
  inherit sonarqube rustPlugin;
  server = withPlugin;
  inherit sonarVersion rustPluginVersion;
}
