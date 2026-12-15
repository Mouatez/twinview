# Ghidra shell for the S8 atoms (src/full/study/ghidra_run.py). Static analysis only: Ghidra headless
# imports and decompiles the ELF files; it never runs them.
# Same nixpkgs pin as cpu.nix -> ghidra 12.1.4 (/nix/store/fgmv6zxxp0qm6a096ld2fakx15j1fqkw-ghidra-12.1.4,
# the version of the feasibility probe).
#   nix-shell nix/ghidra.nix --run 'python -I src/full/study/ghidra_run.py ...'
{ pkgs ? import (builtins.fetchTarball {
    url = "https://github.com/NixOS/nixpkgs/archive/7fd4004d0511991fff3a0524856a9be09e28c5f0.tar.gz";
  }) { } }:
pkgs.mkShell {
  packages = [ pkgs.ghidra pkgs.python3 pkgs.coreutils pkgs.procps ];
  shellHook = ''
    export GHIDRA_HOME=${pkgs.ghidra}/lib/ghidra
    export GHIDRA_VERSION=${pkgs.ghidra.version}
    export PYTHONDONTWRITEBYTECODE=1
  '';
}
