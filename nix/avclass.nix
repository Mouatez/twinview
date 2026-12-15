# AVClass2 (malicialab/avclass 2.8.10, pinned commit): malware family tags from AV labels.
#   nix-build nix/avclass.nix -o <out>; <out>/bin/avclass -f reports.jsonl -hash md5 ...
# Same nixpkgs pin as nix/cpu.nix. AVClass uses only the Python standard library.
{ pkgs ? import (builtins.fetchTarball {
    url = "https://github.com/NixOS/nixpkgs/archive/7fd4004d0511991fff3a0524856a9be09e28c5f0.tar.gz";
  }) { } }:
pkgs.python3Packages.buildPythonApplication {
  pname = "avclass-malicialab";
  version = "2.8.10";
  pyproject = true;
  src = pkgs.fetchFromGitHub {
    owner = "malicialab";
    repo = "avclass";
    rev = "35b0c1548f1f3307286993d5edf959e113f7ea6e";
    sha256 = "0hjsszp8vsfnbl9qxl0vl59pxvkbrnab2x8n7jn0i1s3l8na0c1a";
  };
  build-system = [ pkgs.python3Packages.setuptools ];
  doCheck = false;
}
