# SONARQUBE ДЛЯ VOXELFORGE — ЦЕЛИКОМ ЧЕРЕЗ NIX, БЕЗ ЛОКАЛЬНЫХ БИНАРНИКОВ.
#
# Здесь НЕТ ни одного файла в репозитории: и сервер, и плагин Rust тянутся
# из сети по URL и складываются в /nix/store. В дереве проекта остаются только
# данные сервера (./sonar-local/) — их в git не пускаем (см. .gitignore).
#
# ПЕРВЫЙ ЗАПУСК (один раз, нужна сеть):
#   nix build .#sonar-server
# Nix сам печатает правильный хеш в ошибке вида «got: sha256-…» — вписать его
# ниже вместо lib.fakeHash и повторить. Так же для плагина.
#
# ДАЛЬШЕ — ОФЛАЙН:
#   nix run .#sonar-server              # сервер на http://localhost:9000
#   scripts/sonar-scan.sh               # анализ (SONAR_HOST_URL/SONAR_TOKEN)
#
# ПОЧЕМУ ТАКАЯ ОБЁРТКА.
# 1) /nix/store только для чтения, а SonarQube пишет в data/temp/logs, в
#    <home>/extensions/plugins, <home>/extensions/downloads и <home>/web/deploy.
#    Поэтому домашний каталог сервера «зеркалится» в каталог данных: каталоги
#    создаются настоящими, файлы становятся симлинками в /nix/store. Дублирования
#    байтов нет, а серверу есть куда писать.
# 2) sonar.sh НЕ разбирает -D в аргументах (аргумент — только start|stop|status),
#    зато подставляет SONAR_APP_JAVA_OPTS в командную строку JVM, берёт java из
#    SONAR_JAVA_PATH и кладёт pid в PIDDIR. Пути задаём через SONAR_APP_JAVA_OPTS.
# 3) sonar.sh сам разрешает симлинки и переходит в «настоящий» каталог, поэтому
#    в зеркале лежит КОПИЯ обёрнутого sonar.sh, а не симлинк: иначе home
#    снова оказался бы в /nix/store. Прикладной jar копируется байтами по той
#    же причине (Java определяет home из пути к jar, hardlink через mount
#    /nix/store невозможен) — см. комментарий в обёртке.
{ lib, stdenv, fetchurl, jre_headless, makeWrapper, procps, gnused, gnugrep
, gnutar, gzip, unzip, writeShellScriptBin }:

let
  # Версия и URL — со страницы https://www.sonarsource.com/products/sonarqube/downloads/
  # (ZIP Community Build). Проверено 2026-12-07: актуальный Community Build.
  sonarVersion = "26.11.0.134175";
  sonarUrl = "https://binaries.sonarsource.com/Distribution/sonarqube/sonarqube-${sonarVersion}.zip";

  # Community-плагин Rust. В Community Build 26.11 анализатор Rust больше НЕ
  # в поставке (в lib/extensions есть csharp/java/js/..., rust — нет), ставится
  # вручную: https://github.com/SonarQubeCommunity/sonar-rust/releases
  # Тег без ведущей «v»; рядом выкладывается <jar>.sha256 — хеш ниже ему равен.
  rustPluginVersion = "1.8.1.3395";
  rustPluginUrl = "https://github.com/SonarQubeCommunity/sonar-rust/releases/download/${rustPluginVersion}/sonar-rust-plugin-${rustPluginVersion}.jar";

  # Ключ зеркала: меняется вместе со сборкой сервера и плагина, поэтому старое
  # зеркало (с симлинками в протухший /nix/store) никогда не переиспользуется.
  instanceKey = builtins.substring 0 12
    (builtins.hashString "sha256" "''${sonarqube}''${rustPlugin}");

  sonarqube = stdenv.mkDerivation {
    pname = "sonarqube-community";
    version = sonarVersion;
    src = fetchurl {
      url = sonarUrl;
      # sha256 от скачанного ZIP с binaries.sonarsource.com.
      hash = "sha256-vBi/D5+u1tJ8lmiomrhshLIu3syxBQ++u50yO9UG59w=";
    };
    # sonar.sh ищет ps ЖЁСТКО по /usr/bin/ps и /bin/ps (PATH не смотрит) —
    # на хосте без FHS обоих нет, и скрипт умирает «Unable to locate 'ps'».
    # Правим поиск на «по PATH, иначе прежний путь».
    nativeBuildInputs = [ unzip makeWrapper gnused gnugrep ];

    # sonar.sh ищет ps ЖЁСТКО по /usr/bin/ps и /bin/ps (PATH не смотрит) —
    # на NixOS без FHS обоих нет, и скрипт умирает «Unable to locate 'ps'».
    # Правим поиск на «по PATH, иначе прежний путь».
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
      mkdir -p $out/share $out/bin
      # unpackPhase уже зашёл в sonarqube-<ver>/ (sourceRoot), поэтому
      # дерево берём из текущей директории, а не по глобу sonarqube-*.
      cp -r . "$out/share/sonarqube"
      # Java и флаги JVM — в обёртку sonar.sh: пути к каталогам известны только
      # обёртке с плагином (она знает каталог данных), а SONAR_JAVA_PATH нужен всегда.
      wrapProgram $out/share/sonarqube/bin/linux-x86-64/sonar.sh \
        --prefix PATH : ${lib.makeBinPath [ procps gnugrep ]} \
        --set SONAR_JAVA_PATH ${jre_headless}/bin/java
      ln -s $out/share/sonarqube/bin/linux-x86-64/sonar.sh $out/bin/sonarqube
      runHook postInstall
    '';
  };

  rustPlugin = fetchurl {
    url = rustPluginUrl;
    # Равен sonar-rust-plugin-1.8.1.3395.jar.sha256 из релиза.
    hash = "sha256-KpDbNRXkoWjVnUCxOvSdKnlpxXzOtKDGlCNAbqm9jnU=";
  };

  # Запуск: зеркало дома + плагин Rust в extensions/plugins зеркала.
  withPlugin = writeShellScriptBin "sonarqube-with-rust" ''
    # shellcheck disable=SC2039,SC3040,SC3044
    set -eu
    shopt -s nullglob dotglob

    home=${sonarqube}/share/sonarqube
    plugin=${rustPlugin}
    data="''${SONAR_DATA_DIR:-$PWD/sonar-local}"
    inst="$data/instance-${instanceKey}"

    # Зеркало дерева: каталоги настоящие, файлы — симлинки в /nix/store.
    mirror() {
      local src="$1" dst="$2" e b
      mkdir -p "$dst"
      for e in "$src"/*; do
        b="$(basename "$e")"
        if [ -d "$e" ]; then mirror "$e" "$dst/$b"; else ln -sfn "$e" "$dst/$b"; fi
      done
    }

    # Пересобираем зеркало, если сменились сервер/плагин: файл-маркер хранит,
    # из какого home оно собрано. Иначе install по симлинку из прошлого запуска
    # пишет сквозь него в /nix/store.
    marker="$inst/.nix-instance"
    if [ ! -f "$marker" ] || [ "$(cat "$marker")" != "$home $plugin" ]; then
      rm -rf "$inst"
      mirror "$home" "$inst"
      printf '%s %s' "$home" "$plugin" > "$marker"
    fi

    # sonar.sh разрешает симлинки и уходит в «настоящий» каталог — кладём
    # копию обёрнутого скрипта, чтобы home остался в зеркале.
    mkdir -p "$inst/bin/linux-x86-64"
    # Именно снять симлинк и положить копию: install по симлинку пишет
    # сквозь него в /nix/store.
    # homepath задаём явно: jar в зеркале — симлинк, и без флага Java
    # разрешит его в /nix/store (read-only) и упрётся в «Fail to create
    # .../extensions/downloads».
    rm -f "$inst/bin/linux-x86-64/sonar.sh"
    install -m 0755 "$home/bin/linux-x86-64/sonar.sh" "$inst/bin/linux-x86-64/sonar.sh"

    # Туда же — плагин Rust (в поставки Community Build его нет).
    mkdir -p "$inst/extensions/plugins"
    cp -f "$plugin" "$inst/extensions/plugins/sonar-rust-plugin-${rustPluginVersion}.jar"

    # Прикладной jar — КОПИЕЙ, не симлинком. Java определяет home из
    # расположения своего jar; симлинк она разрешает в /nix/store, и сервер
    # начинает писать в <nix>/extensions/downloads (read-only) — «Fail to
    # create the directory». Hardlink не годится: /nix/store — отдельный
    # mount, ln даёт EXDEV. Это единственный файл, который дублируется
    # байтами (~116 МБ в sonar-local/, в git не попадает).
    for j in "$home"/lib/sonar-application-*.jar "$home"/lib/sonar-shutdowner-*.jar; do
      rm -f "$inst/lib/$(basename "$j")"
      cp "$j" "$inst/lib/$(basename "$j")"
    done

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
