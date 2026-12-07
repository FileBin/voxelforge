{
  description = "voxelforge — GPU-резидентный воксельный движок на решётке BCC";

  # Один вход — это и есть «работает через год»: flake.lock фиксирует точную
  # ревизию nixpkgs, из которой берутся rustc, glslc, spirv-tools, mesa и gcc.
  # flake.lock + Cargo.lock + `--locked` делают сборку воспроизводимой.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];

      # VS Code в nixpkgs — проприетарная бинарная сборка, и часть расширений
      # (pylance, cpptools; vscode-icons — свободная) помечены unfree.
      # Разрешаем ровно это и только для редакторской оболочки .#vscode;
      # на пакеты и проверки флаг никак не влияет.
      pkgsFor = system: import nixpkgs {
        inherit system;
        config.allowUnfreePredicate = pkg:
          let name = nixpkgs.lib.getName pkg;
          in name == "vscode" || nixpkgs.lib.hasPrefix "vscode-extension" name;
      };

      forAll = f: nixpkgs.lib.genAttrs systems (system: f system (pkgsFor system));

      # SonarQube: сервер и плагин Rust тянутся fetchurl'ом в /nix/store.
      # Один флейк, отдельного нет; реализация — в nix/sonar.nix.
      sonarFor = system: pkgs: import ./nix/sonar.nix {
        inherit (pkgs) lib stdenv fetchurl jre_headless makeWrapper procps gnused
          gnugrep gnutar gzip unzip writeShellScriptBin;
      };

      toolchain = pkgs: with pkgs; [
        cargo
        rustc
        rustfmt
        clippy
        gcc
        cmake
        ninja
        pkg-config
        shaderc
        spirv-tools
        vulkan-headers
        vulkan-loader
        vulkan-tools
        sdl3
        # CPU-Vulkan (lavapipe) — headless-прогоны и CI, без касания GPU
        mesa
        wayland
        wayland-protocols
        libxkbcommon
      ];
    in
    {
      apps = forAll (system: pkgs:
        let
          engine = self.packages.${system}.default;

          help = pkgs.writeShellApplication {
            name = "voxelforge";
            text = ''
              echo "voxelforge — воксельный движок на решётке BCC"
              echo ""
              echo "  nix run .#world     мир: снаряд влетает в BCC-плиту, она раскалывается,"
              echo "                      осколки дробят ячейки 0.28 → 0.14 → 0.07 м"
              echo "  nix run .#viewer    локальный сервер вьюера (http://localhost:8080)"
              echo "  nix run .#ref       CPU-эталон (оракул для тестов), полный CLI"
              echo ""
              echo "  результат → demos/out/world.vfw; смотреть: nix run .#viewer"
              echo "  флаги движка: --frames --substeps --iterations --out --shaders --quiet"
            '';
          };

          viewer = pkgs.writeShellApplication {
            name = "voxelforge-viewer";
            runtimeInputs = [ pkgs.python3 ];
            text = ''
              if [ -f viewer/index.html ]; then
                root="$(pwd)"
              else
                root="${self}"
              fi
              echo "вьюер: http://localhost:8080/viewer/index.html"
              echo "мир:    http://localhost:8080/viewer/index.html?file=../demos/out/world.vfw"
              echo "Ctrl+C — остановить"
              exec python3 -m http.server 8080 --directory "$root"
            '';
          };

          # Живое окно: настоящая видеокарта, мышь и стрельба. Никакого
          # lavapipe — он не умеет показать окно.
          live = pkgs.writeShellApplication {
            name = "voxelforge-live";
            runtimeInputs = [ pkgs.vulkan-loader pkgs.sdl3 ];
            text = ''
              # Кэш шейдеров Mesa — в отдельную папку: иначе наш процесс пишет
              # в общий ~/.cache/mesa_shader_cache, которым пользуются KWin и
              # Electron, и битая запись ломает отрисовку у всего рабочего стола
              # (квады композитора начинают выводиться обрезанными).
              export MESA_SHADER_CACHE_DIR="''${MESA_SHADER_CACHE_DIR:-''${XDG_CACHE_HOME:-$HOME/.cache}/voxelforge-mesa}"
              # БЭКЕНД ОКНА — ПО ТОМУ, ЧТО РЕАЛЬНО ЕСТЬ. SDL выбирает драйвер по
              # переменным окружения и молча не открывает окно, если выбранный
              # путь недоступен: в песочнице Hermes бывает DISPLAY=:0 без
              # X-сокета, и тогда SDL лезет в X11 вхолостую. Проверяем сокеты:
              # сначала Wayland (там окно настоящее), потом X11, иначе — как есть.
              # ЖИВОЕ ОКНО НЕ МОЖЕТ РАБОТАТЬ НА ПРОГРАММНОМ ICD. Если в оболочке
              # остался VK_ICD_FILENAMES из прогонов (lavapipe/lvp), драйвер
              # выбирается программный — расширений поверхности нет, окна нет.
              # Снимаем его здесь; вернуть можно через VF_KEEP_ICD=1.
              if [ -n "''${VK_ICD_FILENAMES:-}" ] && [ "''${VF_KEEP_ICD:-0}" != 1 ]; then
                echo "voxelforge: VK_ICD_FILENAMES=''${VK_ICD_FILENAMES} снят — окну нужен настоящий драйвер (вернуть: VF_KEEP_ICD=1)" >&2
                unset VK_ICD_FILENAMES
              fi
              if [ -z "''${SDL_VIDEODRIVER:-}" ]; then
                wl="''${WAYLAND_DISPLAY:-}"
                [ -n "$wl" ] && [ "''${wl#/}" = "$wl" ] && wl="''${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/$wl"
                if [ -n "''${WAYLAND_DISPLAY:-}" ] && [ -S "$wl" ]; then
                  export SDL_VIDEODRIVER=wayland
                else
                  xs="''${DISPLAY#*:}"; xs="''${xs%%.*}"
                  if [ -n "''${DISPLAY:-}" ] && [ -S "/tmp/.X11-unix/X$xs" ]; then
                    export SDL_VIDEODRIVER=x11
                  fi
                fi
              fi
              # Шейдеры принадлежат рапперу: он их и передаёт (и аргументом, и в
              # окружение), так что запуск никогда не зависит от того, что лежит
              # в репозитории или в чужом каталоге сборки.
              export VF_SHADERS=${self.packages.${system}.spirv}
              # ДЕФОЛТЫ ИЗ РЕПОЗИТОРИЯ: файлы лежат рядом и попадают в замыкание,
              # поэтому `nix run .#live` откуда угодно берёт physics.conf и
              # scene.conf из сборки — это «значения для всех». Юзер перекрывает
              # их файлом в текущей папке, в ~/.config/voxelforge/ или одной
              # переменной VF_<КЛЮЧ> (например VF_BULLET_MASS=16).
              export VF_PHYSICS_CONF_DEFAULT=${self.packages.${system}.config}/physics.conf
              export VF_SCENE_CONF_DEFAULT=${self.packages.${system}.config}/scene.conf
              # Путь контактов НЕ фиксируем: по умолчанию SDF-поля (VF_COLLIDE=sdf),
              # старый тет-путь — VF_COLLIDE=gpu. Пусть решает код, а не обёртка.
              exec ${self.packages.${system}.live}/bin/voxelforge-live \
                --shaders ${self.packages.${system}.spirv} "$@"
            '' + ''
            '';
          };

          # Показать действующие physics.conf/scene.conf и выйти. `--print-config`
          # обрабатывается ДО создания устройства и окна, поэтому GPU, SPIR-V и
          # дисплей не нужны.
          config = pkgs.writeShellApplication {
            name = "voxelforge-config";
            text = ''
              # через раппер live: он подставляет репозиторные physics.conf/scene.conf
              exec ${live}/bin/voxelforge-live --print-config "$@"
            '';
          };

          # Снимок сцены в окне: nix run .#snapshot -- путь/файл.vfsnap [флаги].
          # Раппер live сам выставляет Wayland-бэкенд и шейдеры, поэтому здесь
          # только подстановка --load и проверка аргумента.
          snapshot = pkgs.writeShellApplication {
            name = "voxelforge-snapshot";
            text = ''
              if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
                echo "использование: nix run .#snapshot -- путь/к/scene.vfsnap [--substeps N] [--iterations N]"
                [ $# -lt 1 ] && exit 2
                exit 0
              fi
              exec ${live}/bin/voxelforge-live --load "$@"
            '';
          };

          # То же живое окно, но со слоем валидации. Слой подключается ТОЛЬКО
          # через VK_LAYER_PATH: LD_LIBRARY_PATH здесь был бы ошибкой — он
          # подсовывает загрузчик и Mesa из замыкания слоя, и в одной сессии
          # оказываются две разные RADV (в логах это давало mesa-26.2.2 рядом
          # с системной). Драйвер и загрузчик должны быть системными.
          #   nix run .#validation                  — ядро + sync
          #   VF_VALIDATION_SYNC=0 nix run .#validation — только ядро
          validation = pkgs.writeShellApplication {
            name = "voxelforge-live-validation";
            runtimeInputs = [ pkgs.vulkan-loader pkgs.sdl3 ];
            text = ''
              export MESA_SHADER_CACHE_DIR="''${MESA_SHADER_CACHE_DIR:-''${XDG_CACHE_HOME:-$HOME/.cache}/voxelforge-mesa}"
              export VK_LAYER_PATH="${pkgs.vulkan-validation-layers}/share/vulkan/explicit_layer.d"
              export VF_VALIDATION="''${VF_VALIDATION:-1}"
              export VF_VALIDATION_SYNC="''${VF_VALIDATION_SYNC:-1}"
              echo "[validation] слой: $VK_LAYER_PATH"
              echo "[validation] загрузчик и драйвер — системные (LD_LIBRARY_PATH не задан)"
              exec ${self.packages.${system}.live}/bin/voxelforge-live \
                --shaders ${self.packages.${system}.spirv} "$@"
            '';
          };

          # Мир: движок считает на видеокарте. В CI остаётся lavapipe.
          world = pkgs.writeShellApplication {
            name = "voxelforge-world";
            runtimeInputs = [ pkgs.mesa pkgs.vulkan-loader ];
            text = ''
              out="''${OUT_DIR:-demos/out}"
              mkdir -p "$out"
              if [ -z "''${VK_ICD_FILENAMES:-}" ]; then
                for lvp in ${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.*.json; do
                  [ -e "$lvp" ] && export VK_ICD_FILENAMES="$lvp" && break
                done
              fi
              ${engine}/bin/voxelforge \
                --shaders ${self.packages.${system}.spirv} \
                --out "$out/world.vfw" "$@"
              echo ""
              echo "смотреть: nix run .#viewer → перетащить $out/world.vfw"
            '';
          };

          # Живое окно под виртуальным композитором (sway headless + lavapipe):
          # то же, что check `live-headless`, но обычной командой.
          #   nix run .#headless -- 200 20,60,120
          headless = pkgs.writeShellApplication {
            name = "voxelforge-headless";
            runtimeInputs = [ pkgs.sway-unwrapped pkgs.mesa pkgs.util-linux pkgs.dbus pkgs.coreutils ];
            text = ''
              export VF_SHADERS=${self.packages.${system}.spirv}
              # То же, что в окне: коллизия и пары на устройстве.
              export VF_COLLIDE="''${VF_COLLIDE:-gpu}"
              export VF_PAIRS="''${VF_PAIRS:-gpu}"
              export MESA_SHADER_CACHE_DIR="''${MESA_SHADER_CACHE_DIR:-''${XDG_CACHE_HOME:-$HOME/.cache}/voxelforge-mesa}"
              export SWAY_BIN=${pkgs.sway-unwrapped}/bin/sway
              if [ -z "''${VK_ICD_FILENAMES:-}" ]; then
                for lvp in ${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.*.json; do
                  [ -e "$lvp" ] && export VK_ICD_FILENAMES="$lvp" && break
                done
              fi
              exec bash ${./scripts/headless-run.sh} ${self.packages.${system}.live}/bin/voxelforge-live "$@"
            '';
          };

          # Разведочные примеры: nix run .#probe -- probe_time
          probe = pkgs.writeShellApplication {
            name = "voxelforge-probe";
            runtimeInputs = [ pkgs.mesa pkgs.vulkan-loader pkgs.coreutils ];
            text = ''
              if [ $# -lt 1 ]; then
                echo "voxelforge-probe <имя> [аргументы], есть:"
                for f in ${self.packages.${system}.probes}/bin/*; do echo "  $(basename "$f")"; done
                exit 0
              fi
              probe_name="$1"; shift
              export VF_SHADERS=${self.packages.${system}.spirv}
              if [ -z "''${VK_ICD_FILENAMES:-}" ]; then
                for lvp in ${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.*.json; do
                  [ -e "$lvp" ] && export VK_ICD_FILENAMES="$lvp" && break
                done
              fi
              exec ${self.packages.${system}.probes}/bin/"$probe_name" "$@"
            '';
          };
        in
        {
          default = { type = "app"; program = "${help}/bin/voxelforge"; };
          help = { type = "app"; program = "${help}/bin/voxelforge"; };
          world = { type = "app"; program = "${world}/bin/voxelforge-world"; };
          viewer = { type = "app"; program = "${viewer}/bin/voxelforge-viewer"; };
          live = { type = "app"; program = "${live}/bin/voxelforge-live"; };
          snapshot = { type = "app"; program = "${snapshot}/bin/voxelforge-snapshot"; };
          config = { type = "app"; program = "${config}/bin/voxelforge-config"; };
          validation = { type = "app"; program = "${validation}/bin/voxelforge-live-validation"; };
          headless = { type = "app"; program = "${headless}/bin/voxelforge-headless"; };
          probe = { type = "app"; program = "${probe}/bin/voxelforge-probe"; };
          ref = { type = "app"; program = "${engine}/bin/vf-ref"; };
          /* SONARQUBE (локально, без докера): сервер и плагин Rust тянутся
           * Nix'ом из сети, в репозитории бинарников нет. См. `nix/sonar.nix`. */
          sonar-server = {
            type = "app";
            program = "${(sonarFor system pkgs).server}/bin/sonarqube-with-rust";
          };
        });

      packages = forAll (system: pkgs: {
        /* SonarQube Community Build + плагин Rust, целиком из URL
         * (в репозитории бинарников нет). `nix build .#sonar-server` —
         * собрать; `nix run .#sonar-server` — собрать и поднять. */
        sonar-server = (sonarFor system pkgs).server;
        sonar-rust-plugin = (sonarFor system pkgs).rustPlugin;

        # SPIR-V из GLSL: собирается один раз и передаётся движку путём.
        spirv = pkgs.runCommand "voxelforge-spv" {
          nativeBuildInputs = [ pkgs.shaderc ];
        } ''
          set -eu
          mkdir -p "$out"
          cd ${./shaders}
          # VF_FIELD_TEX — выборка поля через sampler3D (аппаратная
          # трилинейная): так собраны основные варианты всех шейдеров.
          for f in *.comp; do
            glslc -I. -DVF_FIELD_TEX "$f" -o "$out/''${f%.comp}.spv"
          done
          # ПРЕЖНИЙ ПУТЬ (ручная трилинейная из SSBO) — отдельные SPIR-V для
          # A/B и сверки паритета: движок берёт их при VF_FIELD_TEX=0. Один и
          # тот же бинарь, разные шейдеры — так замер «до/после» не зависит от
          # версии исполняемого файла.
          for f in sdf_contact ccd marching_tets sdf_tex_probe; do
            glslc -I. "$f.comp" -o "$out/''${f}_ssbo.spv"
          done
          # ГИБРИД (`VF_FIELD_TEX=2`): ранний отсев по ОДНОМУ значению читается
          # `texelFetch` (один тексель, без фильтра), трилинейно — только узлы,
          # прошедшие отсев. Вариант есть лишь у шейдеров, где такой отсев
          # существует (сейчас — только контакт); у остальных режим 2 — это
          # обычный текстурный вариант.
          glslc -I. -DVF_FIELD_TEX -DVF_FIELD_TEX_HYBRID sdf_contact.comp \
            -o "$out/sdf_contact_hybrid.spv"
          for f in view_*.vert view_*.frag; do
            glslc -O -o "$out/''${f%.*}.''${f##*.}.spv" "$f"
          done
          # Пустой или недописанный .spv не должен попасть в store: такой путь потом
          # не отличить от исправного (существует, зарегистрирован), а приложение
          # падает на старте с VUID-VkShaderModuleCreateInfo-codeSize-01085
          # (codeSize = 0) и без внятной причины. Лучше упасть здесь.
          n=0
          for f in "$out"/*.spv; do
            [ -s "$f" ] || { echo "пустой шейдер: $f" >&2; exit 1; }
            [ "$(head -c4 "$f" | od -An -tx1 | tr -d ' \n')" = "03022307" ] || {
              echo "не SPIR-V (нет magic): $f" >&2; exit 1; }
            n=$((n + 1))
          done
          echo "шейдеров собрано: $n"
        '';

        default = pkgs.rustPlatform.buildRustPackage {
          pname = "voxelforge";
          version = "0.0.0";
          src = pkgs.lib.cleanSourceWith {
            src = ./.;
            filter = path: type:
              let base = baseNameOf (toString path);
              in !(builtins.elem base [ "target" "result" "demos" ".direnv" "config" ]);
          };
          cargoLock.lockFile = ./Cargo.lock;
          nativeBuildInputs = [ pkgs.gcc ];
          # headers нужны на этапе сборки C-ядра (build.rs зовёт gcc),
          # loader — на линковке и в рантайме
          buildInputs = [ pkgs.vulkan-headers pkgs.vulkan-loader ];
          meta.mainProgram = "voxelforge";
        };

        /* КОНФИГИ — ОТДЕЛЬНАЯ ДЕРИВАЦИЯ. Правка config/*.conf не меняет
         * исходники движка (каталог `config` исключён из src выше), поэтому
         * Nix пересобирает только эту мелочь и раппер, а не весь Rust/C.
         * Путь стабилен по содержимому: одинаковые файлы — тот же store-путь. */
        config = pkgs.runCommandLocal "voxelforge-config" { } ''
          mkdir -p $out
          cp -r ${./config}/. $out/
        '';

        # Живое окно: тот же движок плюс SDL3-слой и графические конвейеры.
        live = pkgs.rustPlatform.buildRustPackage {
          pname = "voxelforge-live";
          /* Отпечаток сборки: в песочнице .git нет, поэтому хеш передаём
           * отсюда — иначе окно печатает «commit unknown». */
          VF_BUILD_COMMIT = self.dirtyShortRev or self.shortRev or "unknown";
          version = "0.0.0";
          src = pkgs.lib.cleanSourceWith {
            src = ./.; 
            filter = path: type:
              let base = baseNameOf (toString path);
              in !(builtins.elem base [ "target" "result" "demos" ".direnv" "config" ]);
          };
          cargoLock.lockFile = ./Cargo.lock;
          cargoBuildFlags = [ "--features" "live" ];
          doCheck = false;
          nativeBuildInputs = [ pkgs.gcc pkgs.pkg-config ];
          buildInputs = [ pkgs.vulkan-headers pkgs.vulkan-loader pkgs.sdl3 ];
          meta.mainProgram = "voxelforge-live";
        };

        # Разведочные примеры (probe_time, probe_fastshot, ...) отдельной
        # сборкой: `nix run .#probe -- probe_time`.
        probes = pkgs.rustPlatform.buildRustPackage {
          pname = "voxelforge-probes";
          version = "0.0.0";
          src = pkgs.lib.cleanSourceWith {
            src = ./.;
            filter = path: type:
              let base = baseNameOf (toString path);
              in !(builtins.elem base [ "target" "result" "demos" ".direnv" "config" ]);
          };
          cargoLock.lockFile = ./Cargo.lock;
          cargoBuildFlags = [ "-p" "voxelforge-refsim" "--examples" ];
          doCheck = false;
          nativeBuildInputs = [ pkgs.gcc ];
          buildInputs = [ pkgs.vulkan-headers pkgs.vulkan-loader ];
          # buildRustPackage складывает только main-бинарь — забираем примеры сами.
          installPhase = ''
            mkdir -p $out/bin
            for f in $(find target -type f -name 'probe_*' ! -name 'probe_*-*' -perm -u+x); do
              cp "$f" $out/bin/
            done
            for f in $(find target -type f -name 'water_probe' -perm -u+x); do
              cp "$f" $out/bin/
            done
          '';
        };
      });

      checks = forAll (system: pkgs: {
        # Юнит- и интеграционные тесты: BCC-решётка, раскол, подразбиение,
        # физика эталона, сверка CPU и GPU, вода.
        tests = self.packages.${system}.default.overrideAttrs (_: {
          doCheck = true;
          # тестам раскола нужны SPIR-V: без них проверка пропускается
          preCheck = ''
            export VF_SHADERS=${self.packages.${system}.spirv}
            export VK_ICD_FILENAMES="$(ls ${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.*.json | head -n1)"
          '';
        });

        # Живые тесты refsim — С SPIR-V и без права «пропустить».
        #
        # `find_shaders` знает только `shaders/spv`, а `nix build .#spirv`
        # кладёт результат в `shaders/spv-out`. Из-за этого все GPU-тесты
        # уходили в `return`, `cargo test` печатал `ok`, и прогон был зелёным,
        # ничего не проверив. Здесь VF_SHADERS задаётся явно, гоняются ровно
        # четыре набора с SPIR-V (`live`, `gpu`, `water`, `contact_point`),
        # а любая строка `SKIP:` валит проверку — пропуск больше не прячется.
        tests-spirv = self.packages.${system}.default.overrideAttrs (prev: {
          pname = "voxelforge-tests-spirv";
          doCheck = true;
          preCheck = ''
            export VF_SHADERS=${self.packages.${system}.spirv}
            export VK_ICD_FILENAMES="$(ls ${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.*.json | head -n1)"
            # nix-фолбэк внутри теста не нужен: SPIR-V уже дан путём.
            export VF_NO_NIX=1
          '';
          checkPhase = ''
            runHook preCheck
            cargo test -p voxelforge-refsim \
              --test live --test gpu --test water --test contact_point \
              -- --nocapture 2>&1 | tee "$TMPDIR/refsim-tests.log"

            if grep -q '^SKIP:' "$TMPDIR/refsim-tests.log"; then
              echo " ПРОПУЩЕННЫЕ ТЕСТЫ (должны были выполниться):" >&2
              grep '^SKIP:' "$TMPDIR/refsim-tests.log" >&2
              exit 1
            fi
            if ! grep -q 'test result: ok' "$TMPDIR/refsim-tests.log"; then
              echo "ни один набор тестов не отработал — проверить прогон" >&2
              exit 1
            fi
            runHook postCheck
          '';
        });

        # Мир целиком на lavapipe: движок обязан отработать headless и выдать
        # запись, в которой осколки действительно раздробились (форм > тел).
        demo-world = pkgs.runCommand "demo-world" { } ''
          mkdir -p "$out"
          export VK_ICD_FILENAMES="$(ls ${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.*.json | head -n1)"
          ${self.packages.${system}.default}/bin/voxelforge \
            --shaders ${self.packages.${system}.spirv} \
            --frames 60 --out "$out/world.vfw" | tee "$out/log.txt"
          test -s "$out/world.vfw"
          grep -q "раскалывается на" "$out/log.txt"
          echo "мир записан: $(stat -c%s "$out/world.vfw") байт"
        '';

        # Живое окно под виртуальным композитором: sway(headless) + lavapipe.
        # Ловит именно те падения, которые видит пользователь в окне —
        # начиная с segfault в vkQueuePresentKHR из-за pImageIndices = NULL.
        live-headless = pkgs.runCommand "live-headless" {
          nativeBuildInputs = [ pkgs.sway pkgs.mesa pkgs.util-linux pkgs.dbus ];
        } ''
          export HOME="$TMPDIR"
          export VF_SHADERS=${self.packages.${system}.spirv}
          # обёртке sway нужен dbus-демон и /etc/dbus-1: берём бинарь напрямую
          export SWAY_BIN=${pkgs.sway-unwrapped}/bin/sway
          export DBUS_SESSION_BUS_ADDRESS="unix:path=$TMPDIR/bus" 
          bash ${./scripts/headless-run.sh} \
            ${self.packages.${system}.live}/bin/voxelforge-live 120 20,60 \
            | tee "$TMPDIR/live.txt"
          grep -q "HEADLESS exit=0" "$TMPDIR/live.txt"
          grep -qE "cracks=[1-9]" "$TMPDIR/live.txt"
          frames="$(sed -n 's/.*frames=\([0-9]*\).*/\1/p' "$TMPDIR/live.txt" | tail -1)"
          test "''${frames:-0}" -gt 0
          echo "живое окно headless: $frames кадров, трещины есть" > "$out"
        '';

        # Эталон: орбита замыкается, энергия не дрейфует.
        demo-orbit = pkgs.runCommand "demo-orbit" { } ''
          mkdir -p "$out"
          ${self.packages.${system}.default}/bin/vf-ref \
            --scenario orbit --frames 600 --periods 2 --substeps 4 \
            --json "$out/orbit.json" --out "$out/orbit.vfr" | tee "$out/log.txt"
        '';

        # D1 и D2: контакты. Падают, если проникновение > 2 см,
        # остаточная скорость > 2 см/с или стопка просела больше 5%.
        demo-stack = pkgs.runCommand "demo-stack" { } ''
          mkdir -p "$out"
          ${self.packages.${system}.default}/bin/vf-ref \
            --scenario stack --bodies 10 --frames 600 --substeps 8 --iterations 8 \
            --json "$out/stack.json" --out "$out/stack.vfr" | tee "$out/log.txt"
        '';
      });

      devShells = forAll (system: pkgs:
        let
          # Хук общий у default и vscode: редактор не должен терять lavapipe
          # и подсказки по командам.
          devShellHook = ''
            # lavapipe: полностью программный Vulkan. Прогоны по умолчанию идут
            # на нём — он не трогает видеокарту и не может её подвесить.
            if [ -z "''${VK_ICD_FILENAMES:-}" ]; then
              lvp="$(ls ${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.*.json 2>/dev/null | head -n1)"
              if [ -n "$lvp" ]; then export VK_ICD_FILENAMES="$lvp"; fi
            fi
            echo "voxelforge · rustc $(rustc --version | cut -d' ' -f2) · nixpkgs ${builtins.substring 0 7 nixpkgs.rev}"
            [ -n "''${VK_ICD_FILENAMES:-}" ] && echo "  lavapipe: $VK_ICD_FILENAMES"
            echo "  шейдеры: nix build .#spirv -o shaders/spv-out"
            echo "  тесты:   cargo test --locked"
            echo "  мир:     nix run .#world   (или ./target/release/voxelforge --help)"
          '';

          # Редакторская оболочка — та же схема, что devShells.vscode в
          # RiceEngine: VS Code с набором расширений пинится flake'ом, вместе
          # с темой иконок. Здесь — весь RiceEngine-набор плюс расширения
          # под все языки voxelforge: Rust (crates/), C (c/, tools/),
          # GLSL (shaders/), Python (scripts/, tools/), Shell (scripts/),
          # TOML (Cargo.toml), Nix (flake) и vanilla JS (viewer/ — встроенная
          # поддержка, расширение не нужен).
          vscodeWithExtensions = pkgs.vscode-with-extensions.override {
            vscodeExtensions = (with pkgs.vscode-extensions; [
              # C/C++: ядро и отладка через gdb (cppdbg)
              llvm-vs-code-extensions.vscode-clangd
              ms-vscode.cpptools
              ms-vscode.cmake-tools
              ms-vscode.hexeditor
              # Rust: хост-крейты
              rust-lang.rust-analyzer
              # Python: замерные скрипты scripts/*.py, tools/preview.py
              ms-python.python
              ms-python.vscode-pylance
              ms-python.debugpy
              # Shell: прогоны scripts/*.sh
              timonwong.shellcheck
              # TOML: Cargo.toml
              tamasfe.even-better-toml
              # Nix: сам flake
              jnoortheen.nix-ide
              # Тема и утилиты — как в RiceEngine
              vscode-icons-team.vscode-icons
              wmaurer.change-case
              oderwat.indent-rainbow
              ibm.output-colorizer
              usernamehw.errorlens
            ]) ++ pkgs.vscode-utils.extensionsFromVscodeMarketplace [
              # GLSL: проверки glslangValidator и подсветка — те же версии
              # и хеши, что в RiceEngine (в nixpkgs их нет).
              {
                name = "vscode-glsllint";
                publisher = "dtoplak";
                version = "1.9.1";
                sha256 = "sha256-59RNmILdshkAYjpeNz+gjq+WuDKZ/IMNVdzVl8HLFaA=";
              }
              {
                name = "shader";
                publisher = "slevesque";
                version = "1.1.5";
                sha256 = "sha256-Pf37FeQMNlv74f7LMz9+CKscF6UjTZ7ZpcaZFKtX2ZM=";
              }
            ];
          };
        in
        {
        # Инструменты виртуального композитора — только там, где реально
        # запускается scripts/headless-run.sh: они тянут GTK и sway, а в CI
        # это лишние сотни мегабайт.
        headless = pkgs.mkShell {
          name = "voxelforge-headless";
          packages = (toolchain pkgs) ++ [ pkgs.sway pkgs.grim pkgs.util-linux pkgs.gdb ];
          shellHook = ''
            echo "voxelforge · headless: скрипт scripts/headless-run.sh, снимок HEADLESS_SHOT=..., отладка HEADLESS_GDB=1"
          '';
        };

        default = pkgs.mkShell {
          name = "voxelforge";
          packages = toolchain pkgs;
          nativeBuildInputs = [ pkgs.rustPlatform.bindgenHook ];
          RUST_BACKTRACE = "1";
          shellHook = devShellHook;
        };

        # `nix develop .#vscode` (или ./develop.sh) — редактор + полный
        # тулчейн. clang-tools даёт бинарь clangd для расширения, rust-src —
        # исходники std для rust-analyzer, python3 — интерпретатор для
        # расширений и вьюера, shellcheck — анализатор для scripts/*.sh,
        # gdb — отладку cppdbg по C-ядру.
        vscode = pkgs.mkShell {
          name = "voxelforge-vscode";
          packages = (toolchain pkgs) ++ [
            pkgs.clang-tools
            pkgs.python3
            pkgs.shellcheck
            pkgs.gdb
            vscodeWithExtensions
          ];
          nativeBuildInputs = [ pkgs.rustPlatform.bindgenHook ];
          RUST_BACKTRACE = "1";
          # rust-src в свежем nixpkgs — это rustPlatform.rustLibSrc; путь к
          # исходникам std отдаём расширению rust-analyzer через переменную
          # окружения (.vscode/settings.json читает её как ${env:VF_RUST_SRC}).
          shellHook = ''export VF_RUST_SRC="${pkgs.rustPlatform.rustLibSrc}"
          '';
        };
      });
    };
}
