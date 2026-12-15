# Hugging Face CLI (`hf`, from huggingface-hub) at the nixpkgs pin of the other shells. Downloads only.
#   nix-shell nix/hf.nix --run "hf download Mouatez/twinview-iot-malware --repo-type dataset --local-dir <dir>"
{ pkgs ? import (builtins.fetchTarball {
    url = "https://github.com/NixOS/nixpkgs/archive/7fd4004d0511991fff3a0524856a9be09e28c5f0.tar.gz";
  }) { } }:
pkgs.mkShell {
  packages = [ pkgs.python3Packages.huggingface-hub ];
}
