# LaTeX shell for the paper (acmart): build and page images.
#   nix-shell nix/tex.nix --run 'make -C paper'
{ pkgs ? import (builtins.fetchTarball {
    url = "https://github.com/NixOS/nixpkgs/archive/7fd4004d0511991fff3a0524856a9be09e28c5f0.tar.gz";
  }) { } }:
pkgs.mkShell {
  packages = [ pkgs.texlive.combined.scheme-full pkgs.poppler-utils ];
}
