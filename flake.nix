{
  description = "TwinView: IoT malware static and network embeddings (GPU python for training)";

  # Pinned nixpkgs: torch-bin 2.7.0+cu128 (tested with NVIDIA driver 570, CUDA 12.8, Turing sm_75 GPUs).
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/ac62194c3917d5f474c1a844b6fd6da2db95077d";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; config.allowUnfree = true; };
      # transformers / peft / accelerate need `torch`: map it to the prebuilt CUDA wheel.
      # (The source torch is CPU only and its files collide with torch-bin.)
      py = pkgs.python3.override {
        self = py;
        packageOverrides = s: su: { torch = su.torch-bin; };
      };
      gpuPython = py.withPackages (ps: with ps; [
        torch transformers peft accelerate safetensors
        scikit-learn numpy scipy faiss umap-learn
      ]);
    in {
      # `nix build path:.#gpu-python -o <work>/gpy` gives a fixed interpreter (scripts/env.sh does this).
      packages.${system} = {
        gpu-python = gpuPython;
        default = gpuPython;
      };
      devShells.${system} = {
        # GPU shell. libcuda comes from the host driver: scripts/env.sh puts it on LD_LIBRARY_PATH.
        gpu = pkgs.mkShell { packages = [ gpuPython ]; };
        default = self.devShells.${system}.gpu;
      };
    };
}
