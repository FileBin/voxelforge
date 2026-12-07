# ОТДЕЛЬНЫЙ ФЛЕЙК ДЛЯ SONARQUBE — чтобы не трогать основной flake.nix движка.
#
# Всё тянется Nix'ом из сети, в репозитории не лежит ни одного бинарника.
#
#   nix run ./nix/sonar#server          # сервер на http://localhost:9000
#   nix develop ./nix/sonar#            # сканер + clippy в PATH
#
# ПЕРВЫЙ ЗАПУСК (один раз): Nix скажет правильные хеши в сообщении
# «got: sha256-…» — впиши их в ../sonar.nix вместо lib.fakeHash.
{
  description = "SonarQube Community + Rust plugin для voxelforge (локально, без Docker)";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      forAll = f: nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" ]
        (system: f (import nixpkgs { inherit system; }));
    in
    {
      packages = forAll (pkgs:
        let sonar = import ../sonar.nix {
              inherit (pkgs) lib stdenv fetchurl jre_headless makeWrapper unzip writeShellScriptBin;
            };
        in {
          default = sonar.server;
          server = sonar.server;
        });

      apps = forAll (pkgs: {
        default = {
          type = "app";
          program = "${self.packages.${pkgs.system}.server}/bin/sonarqube-with-rust";
        };
        server = self.apps.${pkgs.system}.default;
      });

      devShells = forAll (pkgs: {
        default = pkgs.mkShell {
          packages = [
            pkgs.sonar-scanner-cli
            pkgs.cargo
            pkgs.clippy
            pkgs.rustc
            pkgs.python3
          ];
          shellHook = ''
            echo "Sonar: сервер — nix run ./nix/sonar#server"
            echo "       анализ  — scripts/sonar-scan.sh (SONAR_HOST_URL/SONAR_TOKEN)"
          '';
        };
      });
    };
}
