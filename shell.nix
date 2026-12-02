# Оставлен для `nix-shell` и инструментов, которые ждут shell.nix (direnv,
# расширение VS Code «Nix Environment Selector»). Само окружение живёт в
# flake.nix, поэтому оба входа дают одно и то же:
#
#   nix-shell  ==  nix develop .#vscode
#
# Это полный тулчейн (rustc/cargo, gcc, glslc, spirv-tools, Vulkan, SDL3,
# lavapipe) плюс VS Code с набором расширений под все языки репозитория.
let
  flake = builtins.getFlake (toString ./.);
in
  flake.devShells.${builtins.currentSystem}.vscode
