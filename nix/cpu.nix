# CPU-only shell for Stage 0/1 and P0/P1 (subset, noise filter, census + TLSH, feature extraction, weak labels).
# upx: static decompression only (`upx -d`, P1 iotmalx); it never runs a sample.
# binutils (all targets): `strip` on copies of binaries (E23 file edit only); it never runs a sample.
# Standalone on purpose: the GPU training shell lives in flake.nix.
#   nix-shell nix/cpu.nix --run 'python -I src/feas/subset.py ...'
{ pkgs ? import (builtins.fetchTarball {
    url = "https://github.com/NixOS/nixpkgs/archive/7fd4004d0511991fff3a0524856a9be09e28c5f0.tar.gz";
  }) { } }:
let
  py = pkgs.python3.withPackages (p: with p; [
    pyelftools capstone numpy scipy scikit-learn tokenizers tlsh lightgbm xgboost umap-learn
  ]);
in
pkgs.mkShell {
  packages = [ py pkgs.binutils-unwrapped-all-targets pkgs.tshark pkgs.upx pkgs.unzip pkgs.zip pkgs.sqlite pkgs.rsync pkgs.coreutils pkgs.findutils ];
  shellHook = ''
    export PYTHONDONTWRITEBYTECODE=1
  '';
}
