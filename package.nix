{
  lib,
  stdenv,
  runCommand,
  fetchurl,
  cacert,
  patchelf,
  julia_112-bin,
  src,
}:
let
  # Use the official binary; rebuilding its upstream test suite is not part
  # of building or checking this application.
  julia = julia_112-bin.overrideAttrs { doInstallCheck = false; };
  projectToml = builtins.readFile (src + "/Project.toml");
  project = builtins.fromTOML projectToml;
  manifest = builtins.readFile (src + "/Manifest.toml");
  copyProject = ''
    cp ${builtins.toFile "Project.toml" projectToml} Project.toml
    cp ${builtins.toFile "Manifest.toml" manifest} Manifest.toml
  '';
  lock = builtins.substring 0 12 (builtins.hashString "sha256" manifest);
  # Pkg consults General even for a fully resolved manifest. Pin its compressed
  # snapshot so neither the fetch nor PackageCompiler needs a moving registry.
  registryUuid = "23338594-aafe-5451-b93e-139f81909106";
  registryTree = "b6a666fcc674a0fe3a39a5fa922e55089671f745";
  general = fetchurl {
    url = "https://storage.julialang.net/registry/${registryUuid}/${registryTree}";
    hash = "sha256-fYRhfBzb2lZnJHICBV3A4Rp5hR3lTbl9ZTt5k33PTzQ=";
  };
  fetched = runCommand "war1gus-ai-depot-${lock}" {
    nativeBuildInputs = [ julia ];
    outputHashMode = "recursive";
    outputHashAlgo = "sha256";
    outputHash = "sha256-JLhP/rujQmJwvJEUgxfgoFWtupHKGMbjY3l18iHVbUI=";
    SSL_CERT_FILE = "${cacert}/etc/ssl/certs/ca-bundle.crt";
    JULIA_LOAD_PATH = "@:@stdlib";
    JULIA_PKG_SERVER = "https://pkg.julialang.org";
  } ''
    export HOME=$TMPDIR JULIA_DEPOT_PATH="$TMPDIR/depot:"
    mkdir -p depot/registries "$out"
    cp ${general} depot/registries/General.tar.gz
    cat > depot/registries/General.toml <<'EOF'
    uuid = "${registryUuid}"
    git-tree-sha1 = "${registryTree}"
    path = "General.tar.gz"
    EOF
    ${copyProject}
    julia --startup-file=no --project=. -e '
      using Pkg
      Pkg.instantiate(; update_registry=false, allow_autoprecomp=false, allow_build=false)
    '
    mv depot/{registries,packages,artifacts} "$out/"
  '';
  # Julia JLLs ship /lib64 interpreters. Patch helper programs such as ptxas
  # for both PackageCompiler and development, sharing the large CUDA libraries
  # with the fetched depot rather than copying them into each application.
  depot = runCommand "war1gus-ai-julia-depot" {
    nativeBuildInputs = [ patchelf ];
  } ''
    mkdir -p "$out/packages"
    ln -s ${fetched}/registries "$out/"
    ln -s ${fetched}/packages/* "$out/packages/"
    # PackageCompiler loads extensions even on GPU-less builders and hosts.
    # MLDataDevices 1.17.10 calls first(drivers()) through devices() unconditionally.
    rm "$out/packages/MLDataDevices"
    cp -rs --no-preserve=mode ${fetched}/packages/MLDataDevices "$out/packages/"
    ext=$(echo "$out"/packages/MLDataDevices/*/ext/oneAPIExt.jl)
    substitute "$ext" "$ext.new" --replace-fail 'for dev in oneAPI.devices()' \
      'oneAPI.functional() || return nothing
        for dev in oneAPI.devices()'
    mv -f "$ext.new" "$ext"
    cp -rs --no-preserve=mode ${fetched}/artifacts "$out/"
    for tool in "$out"/artifacts/*/bin/*; do
      if isELF "$tool" && patchelf --print-interpreter "$tool" >/dev/null 2>&1; then
        patchelf --set-interpreter ${stdenv.cc.bintools.dynamicLinker} --output "$tool.new" "$tool"
        chmod +x "$tool.new"
        mv -f "$tool.new" "$tool"
      fi
    done
  '';
  offline = {
    nativeBuildInputs = [ julia ];
    JULIA_LOAD_PATH = "@:@stdlib";
    # Pkg's REPL extension initializes LibGit2 for local repositories even
    # offline; the sandbox's default SSL_CERT_FILE does not exist.
    SSL_CERT_FILE = "${cacert}/etc/ssl/certs/ca-bundle.crt";
    JULIA_PKG_OFFLINE = "true";
    JULIA_CPU_TARGET = "generic";
    OPENBLAS_NUM_THREADS = "1";
  };
  # Match PackageCompiler's --pkgimages=no invocation. These caches only
  # depend on the locked environment, not on edits to the model or server.
  compiled = runCommand "war1gus-ai-precompiled" offline ''
    ${copyProject}
    export HOME=$TMPDIR JULIA_DEPOT_PATH="$TMPDIR/cache:${depot}:"
    export JULIA_NUM_PRECOMPILE_TASKS=$NIX_BUILD_CORES
    # JULIA_CPU_TARGET controls emitted images, not the JIT CPU probes
    # run by packages such as Random123 in precompilation subprocesses.
    julia --startup-file=no --cpu-target="$JULIA_CPU_TARGET" --pkgimages=no --project=. -e '
      Base.Precompilation.precompilepkgs(${builtins.toJSON (builtins.attrNames project.deps)}; strict=true, fancyprint=false)
    '
    mkdir -p "$out"
    mv cache/compiled "$out/"
  '';
in
assert julia.version == (builtins.fromTOML manifest).julia_version;
stdenv.mkDerivation {
  pname = "war1gus-ai";
  inherit (project) version;
  src = lib.fileset.toSource {
    root = src;
    fileset = lib.fileset.unions (map (path: src + "/${path}") [
      "Project.toml"
      "Manifest.toml"
      "src"
      "compile.jl"
      "precompile.jl"
      "launcher.sh"
    ]);
  };

  inherit (offline) nativeBuildInputs SSL_CERT_FILE JULIA_LOAD_PATH JULIA_PKG_OFFLINE JULIA_CPU_TARGET OPENBLAS_NUM_THREADS;
  WAR1GUS_AI_TRAIN_DEVICE = "cpu";
  buildPhase = ''
    runHook preBuild
    export HOME=$TMPDIR JULIA_DEPOT_PATH="$TMPDIR/depot:${compiled}:${depot}:"
    export JULIA_NUM_PRECOMPILE_TASKS=$NIX_BUILD_CORES JULIA_IMAGE_THREADS=$NIX_BUILD_CORES
    julia --startup-file=no --cpu-target="$JULIA_CPU_TARGET" --pkgimages=no \
      --threads="$NIX_BUILD_CORES" --optimize=3 --project=. compile.jl --incremental
    runHook postBuild
  '';
  installPhase = ''
    runHook preInstall
    mv build "$out"
    mv "$out/bin/War1gusAI" "$out/bin/War1gusAI.bin"
    substitute launcher.sh "$out/bin/War1gusAI" --subst-var out
    chmod +x "$out/bin/War1gusAI"
    runHook postInstall
  '';
  dontStrip = true;
  dontPatchELF = true;
  passthru = { inherit julia depot; };
  meta = {
    mainProgram = "War1gusAI";
    platforms = [ "x86_64-linux" ];
  };
}
