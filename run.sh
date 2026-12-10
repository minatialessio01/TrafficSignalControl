#!/usr/bin/env bash
# Launcher: everything runs inside the Docker image (CityFlow builds only on Linux).
#
#   ./run.sh build                     build the image (once, ~10 min)
#   ./run.sh download-models           fetch the trained weights into models/
#   ./run.sh list                      list models and groups
#   ./run.sh evaluate <models|groups>  evaluate (add --quick for 7 configs instead of 38)
#   ./run.sh train <models|groups>     train with the thesis protocol, then evaluate
#   ./run.sh demo <model>              replay in the browser at http://localhost:8080
#   ./run.sh shell                     bash inside the container
#
# Any other arguments are passed to scripts/main.py (see `./run.sh --help`).
set -euo pipefail

IMAGE="${IMAGE:-traffic-signal-control}"
cd "$(dirname "$0")"

if [ "${1:-}" = "build" ]; then
    if [ -d .git ]; then
        git submodule update --init --recursive || echo "Warning: could not update submodules, using CityFlow/ as is." >&2
    fi
    if [ ! -f CityFlow/setup.py ]; then
        echo "CityFlow/ is empty: clone with --recursive or run 'git submodule update --init --recursive'." >&2
        exit 1
    fi
    exec docker build -t "$IMAGE" .
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "Docker image '$IMAGE' not found: run './run.sh build' first." >&2
    exit 1
fi

DOCKER_ARGS=(--rm -v "$PWD":/workspace -w /workspace)
[ -t 0 ] && [ -t 1 ] && DOCKER_ARGS+=(-it)
# On Linux, run as the calling user so files in outputs/ and models/ are not owned by root.
if [ "$(uname -s)" = "Linux" ]; then
    DOCKER_ARGS+=(--user "$(id -u):$(id -g)" -e HOME=/tmp)
fi

if [ "${1:-}" = "shell" ]; then
    exec docker run "${DOCKER_ARGS[@]}" "$IMAGE" bash
fi

if [ "${1:-}" = "demo" ]; then
    PORT=8080
    prev=""
    for arg in "$@"; do
        [ "$prev" = "--port" ] && PORT="$arg"
        prev="$arg"
    done
    DOCKER_ARGS+=(-p "$PORT:$PORT")
fi

exec docker run "${DOCKER_ARGS[@]}" "$IMAGE" python scripts/main.py "$@"
