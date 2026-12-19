#!/bin/sh

app_dir=@out@

# PackageCompiler appends its own depot. Keep writable scratch space in front
# of it, and don't let a development shell shadow the bundled artifacts.
unset JULIA_PROJECT JULIA_LOAD_PATH
export JULIA_DEPOT_PATH="${XDG_CACHE_HOME:-$HOME/.cache}/war1gus/julia"
export JULIA_PKG_OFFLINE=true

# Keep the packaged application responsive while PPO updates run in its worker.
# An explicitly supplied value, including an intentionally empty one, is left alone.
if [ "${JULIA_NUM_THREADS+x}" != x ]; then
    JULIA_NUM_THREADS=2
fi
export JULIA_NUM_THREADS

# OpenBLAS otherwise inherits machine-wide thread counts for tiny policy matrices.
# Respect any caller-provided value, even an intentionally empty one.
if [ "${OPENBLAS_NUM_THREADS+x}" != x ]; then
    OPENBLAS_NUM_THREADS=1
fi
export OPENBLAS_NUM_THREADS

export LD_LIBRARY_PATH="$app_dir/lib/julia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:/run/opengl-driver/lib"
exec "$app_dir/bin/War1gusAI.bin" "$@"
