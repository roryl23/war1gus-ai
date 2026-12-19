{
  description = "War1gusAI Julia policy server";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      ai = pkgs.callPackage ./package.nix { src = ./.; };
    in {
      packages.${system} = {
        default = ai;
        inherit (ai) depot;
      };
      apps.${system}.default = {
        type = "app";
        program = pkgs.lib.getExe ai;
      };
      devShells.${system}.default = pkgs.mkShell {
        packages = [ ai.julia pkgs.cmake pkgs.lua5_1 (pkgs.python3.withPackages (ps: [ ps.pytest ])) ];
        JULIA_LOAD_PATH = "@:@stdlib";
        shellHook = ''
          export JULIA_PROJECT="$PWD"
          export JULIA_DEPOT_PATH="$PWD/.julia:${ai.depot}:"
        '';
      };
      checks.${system}.server = pkgs.runCommand "war1gus-ai-server-check" { } ''
        export HOME=$TMPDIR XDG_STATE_HOME=$TMPDIR/state
        printf 'stop\n' | ${pkgs.lib.getExe ai} --host 127.0.0.1 --port 49871
        grep -q server_start state/war1gus/War1gusAI.log
        grep -q server_stop state/war1gus/War1gusAI.log
        touch "$out"
      '';
    };
}
