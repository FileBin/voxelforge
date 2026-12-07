# SONARQUBE ДЛЯ VOXELFORGE — ЦЕЛИКОМ ЧЕРЕЗ NIX, БЕЗ ЛОКАЛЬНЫХ БИНАРНИКОВ.
#
# Здесь НЕТ ни одного файла в репозитории: и сервер, и плагин Rust тянутся
# из сети по URL и складываются в /nix/store. В дереве проекта остаются только
# данные сервера (./sonar-local/data) — их в git не пускаем (см. .gitignore).
#
# ПЕРВЫЙ ЗАПУСК (один раз, нужна сеть):
#   nix build .#sonar-server
# Nix сам скажет правильный хеш в ошибке вида «got: sha256-…» — впиши его
# ниже вместо lib.fakeHash и повтори. Так же для плагина.
#
# ДАЛЬШЕ — ОФЛАЙН:
#   nix run .#sonar-server        # сервер на http://localhost:9000
#   nix develop .#sonar           # shell: сканер + clippy в PATH
#   scripts/sonar-scan.sh         # анализ (использует SONAR_HOST_URL/TOKEN)
{ lib, stdenv, fetchurl, jre_headless, makeWrapper, unzip, writeShellScriptBin }:

let
  # Версия и URL — с https://www.sonarsource.com/products/sonarqube/downloads/
  # (ZIP Community Build). Меняется вместе с версией; хеш — после первой сборки.
  sonarVersion = "26.11.0.134175";
  sonarUrl = "https://binaries.sonarsource.com/Distribution/sonarqube/sonarqube-${sonarVersion}.zip";

  # Community-плагин Rust (в Community Build 26.11+ анализатор Rust вынесен
  # из поставки): https://github.com/SonarQubeCommunity/sonar-rust/releases
  rustPluginVersion = "0.3.0";
  rustPluginUrl = "https://github.com/SonarQubeCommunity/sonar-rust/releases/download/v${rustPluginVersion}/sonar-rust-plugin-${rustPluginVersion}.jar";

  sonarqube = stdenv.mkDerivation {
    pname = "sonarqube-community";
    version = sonarVersion;
    src = fetchurl {
      url = sonarUrl;
      hash = lib.fakeHash; # ← заменить на хеш из сообщения Nix
    };
    nativeBuildInputs = [ unzip makeWrapper ];
    dontConfigure = true;
    dontBuild = true;
    installPhase = ''
      runHook preInstall
      mkdir -p $out/share $out/bin
      cp -r sonarqube-* $out/share/sonarqube
      # Данные и плагины — в каталоге проекта, а не в /nix/store (он только для чтения).
      wrapProgram $out/share/sonarqube/bin/linux-x86-64/sonar.sh \
        --set JAVA_HOME ${jre_headless} \
        --set SONAR_HOME $out/share/sonarqube \
        --add-flags "-Dsonar.path.data=\''${SONAR_DATA_DIR:-$PWD/sonar-local/data}"
      ln -s $out/share/sonarqube/bin/linux-x86-64/sonar.sh $out/bin/sonarqube
      runHook postInstall
    '';
  };

  rustPlugin = fetchurl {
    url = rustPluginUrl;
    hash = lib.fakeHash; # ← заменить на хеш из сообщения Nix
  };

  # Кладём jar в каталог плагинов рядом с данными — так Nix-сервер видит его
  # без записи в /nix/store.
  withPlugin = writeShellScriptBin "sonarqube-with-rust" ''
    set -eu
    data="''${SONAR_DATA_DIR:-$PWD/sonar-local/data}"
    mkdir -p "$data/extensions/plugins"
    cp -f ${rustPlugin} "$data/extensions/plugins/sonar-rust-plugin.jar"
    export SONAR_DATA_DIR="$data"
    exec ${sonarqube}/bin/sonarqube "$@"
  '';
in
{
  inherit sonarqube rustPlugin;
  server = withPlugin;
}
