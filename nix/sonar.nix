# SONARQUBE ДЛЯ VOXELFORGE — ЦЕЛИКОМ ЧЕРЕЗ NIX, БЕЗ ЛОКАЛЬНЫХ БИНАРНИКОВ.
#
# Здесь НЕТ ни одного файла в репозитории: и сервер, и плагин Rust тянутся
# из сети по URL и складываются в /nix/store. В дереве проекта остаются только
# данные сервера (./sonar-local/, в .gitignore).
#
# ЗАПУСК:
#   nix run .#sonar-server              # http://localhost:9000 (admin/admin)
#   scripts/sonar-scan.sh               # анализ (SONAR_HOST_URL/SONAR_TOKEN)
#
# ПОЧЕМУ ТАКАЯ ОБЁРТКА (всё это — цена «read-only /nix/store без Docker'а»):
# 1) SonarQube пишет в data/temp/logs и в <home>/extensions/{plugins,downloads},
#    <home>/web/deploy, а <home> лежит в /nix/store. Поэтому домашний каталог
#    «зеркалится» в каталог данных: каталоги создаются настоящими, файлы —
#    симлинки в /nix/store. Байты не дублируются (кроме прикладного jar, см. 3).
# 2) sonar.sh НЕ понимает -D в аргументах (аргумент — start|stop|status), зато
#    подставляет SONAR_APP_JAVA_OPTS в командную строку JVM, берёт java из
#    SONAR_JAVA_PATH и кладёт pid в PIDDIR. Пути задаём через SONAR_APP_JAVA_OPTS.
#    Никакого wrapProgram: обёртка exec'ит скрипт по абсолютному пути в
#    /nix/store, а sonar.sh разрешает симлинки и объявляет home = /nix/store —
#    ровно то, от чего мы убегаем. Вместо этого зеркало получает НАСТОЯЩИЙ
#    sonar.sh, а окружение выставляет скрипт-обёртка ниже.
# 3) Java определяет home из расположения своего jar. Симлинк она разрешает в
#    /nix/store и упирается в «Fail to create .../extensions/downloads», а
#    hardlink через mount /nix/store невозможен (EXDEV). Поэтому прикладной jar
#    в зеркале — копия (~116 МБ в ./sonar-local/, не в git).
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

  # Ключ зеркала: меняется вместе со сборками сервера и плагина, поэтому зеркало
  # с симлинками в протухший /nix/store никогда не переиспользуется.
  instanceKey = builtins.substring 0 12
    (builtins.hashString "sha256" "${sonarqube}\n${rustPlugin}");

  # Запуск: зеркало home + плагин Rust в extensions/plugins зеркала.
  withPlugin = writeShellScriptBin "sonarqube-with-rust" ''
    # shellcheck disable=SC2039,SC3040,SC3044
    set -eu
    shopt -s nullglob dotglob

    home=${sonarqube}/share/sonarqube
    plugin=${rustPlugin}
    data="''${SONAR_DATA_DIR:-$PWD/sonar-local}"
    inst="$data/instance-${instanceKey}"

    export SONAR_JAVA_PATH=${jre_headless}/bin/java
    # ps и grep нужны самому sonar.sh (он запускается до любой нашей обёртки).
    export PATH="${lib.makeBinPath [ procps gnugrep ]}:$PATH"

    # Зеркало дерева: каталоги настоящие, файлы — симлинки в /nix/store.
    mirror() {
      local src="$1" dst="$2" e b
      mkdir -p "$dst"
      for e in "$src"/*; do
        b="$(basename "$e")"
        if [ -d "$e" ]; then mirror "$e" "$dst/$b"; else ln -sfn "$e" "$dst/$b"; fi
      done
    }

    marker="$inst/.nix-instance"
    if [ ! -f "$marker" ] || [ "$(cat "$marker")" != "$home $plugin" ]; then
      rm -rf "$inst"
      mirror "$home" "$inst"
      printf '%s %s' "$home" "$plugin" > "$marker"
    fi

    # sonar.sh разрешает симлинки и уходит в «настоящий» каталог, поэтому в
    # зеркале лежит его копия: иначе home снова стал бы /nix/store.
    mkdir -p "$inst/bin/linux-x86-64"
    rm -f "$inst/bin/linux-x86-64/sonar.sh"
    install -m 0755 "$home/bin/linux-x86-64/sonar.sh" "$inst/bin/linux-x86-64/sonar.sh"

    # Прикладной jar — тоже копия (см. п.3 сверху): Java берёт home из пути к jar.
    for j in "$home"/lib/sonar-application-*.jar "$home"/lib/sonar-shutdowner-*.jar; do
      rm -f "$inst/lib/$(basename "$j")"
      cp "$j" "$inst/lib/$(basename "$j")"
    done

    # Плагин Rust — сюда же (в поставки Community Build его нет).
    mkdir -p "$inst/extensions/plugins"
    cp -f "$plugin" "$inst/extensions/plugins/sonar-rust-plugin-${rustPluginVersion}.jar"

    mkdir -p "$data/temp" "$data/logs"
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
