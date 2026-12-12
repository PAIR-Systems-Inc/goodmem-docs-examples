#!/bin/sh
set -eu
cd "$(dirname "$0")"
project="memory-probe-$(date +%s)-$$"
compose() { docker compose -f compose.yaml -p "$project" "$@"; }
cleanup() {
    compose down --volumes >&2
    # Compose run --rm leaves the one-off runner image behind.
    docker image rm "$project-probe:latest" >&2
}
compose build probe >&2
trap cleanup EXIT
compose run --rm --use-aliases -T probe
