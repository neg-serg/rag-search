{
  description = "rag-search — local vector search over Markdown notes, with optional reranking and answers";

  # The host calls package.nix against its own package set. This pin controls
  # standalone builds and CI only; keep it aligned with the host's nixpkgs.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/113c61690ba6e41a3ad5d24e97c0e34f87667543";

  outputs =
    { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      packages = forAllSystems (pkgs: {
        default = pkgs.callPackage ./package.nix { };
      });

      checks = forAllSystems (pkgs: {
        build = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
        # The suite uses only the Python stdlib and temporary directories: no
        # model, network, GPU or running service is needed. Copy the checkout
        # out of the store so Python never needs to write bytecode there.
        unit = pkgs.runCommand "rag-search-unit-tests" { nativeBuildInputs = [ pkgs.python3 ]; } ''
          cp -r ${self} src
          cd src
          PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
          touch $out
        '';
      });

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [
            pkgs.python3
            pkgs.nixfmt
          ];
        };
      });

      formatter = forAllSystems (pkgs: pkgs.nixfmt);
    };
}
