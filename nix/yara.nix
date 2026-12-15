# YARA shell for E19 U2(c): yara CLI + yara-python (static scan of in-memory bytes; it never runs a sample).
#   nix-shell nix/yara.nix --run 'python -I src/full/study/yara_e19.py ...'
{ pkgs ? import (builtins.fetchTarball {
    url = "https://github.com/NixOS/nixpkgs/archive/7fd4004d0511991fff3a0524856a9be09e28c5f0.tar.gz";
  }) { } }:
let
  py = pkgs.python3.withPackages (p: with p; [ yara-python numpy ]);
in
pkgs.mkShell {
  packages = [ py pkgs.yara ];
  shellHook = ''
    export PYTHONDONTWRITEBYTECODE=1
  '';
}
