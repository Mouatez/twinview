# Paper material shell (F6, paper figures g01-g22): matplotlib figures, tables, SVG -> PDF/PNG (librsvg), umap-learn (g14). No sample is read or run.
#   nix-shell nix/paper.nix --run 'python -I src/full/paper/make_all.py'
{ pkgs ? import (builtins.fetchTarball {
    url = "https://github.com/NixOS/nixpkgs/archive/7fd4004d0511991fff3a0524856a9be09e28c5f0.tar.gz";
  }) { } }:
let
  py = pkgs.python3.withPackages (p: with p; [ numpy scipy scikit-learn matplotlib umap-learn ]);
in
pkgs.mkShell {
  packages = [ py pkgs.librsvg pkgs.dejavu_fonts ];
  shellHook = ''
    export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
    # Fixed BLAS partition: float32 cosine ties (g02, g21) depend on the thread count; the paper figures used 32.
    export OPENBLAS_NUM_THREADS=32 OMP_NUM_THREADS=32
  '';
}
