#!/bin/sh
set -eu
cd "$(dirname "$0")"
project="grok-census-$(date +%s)-$$"
compose() { docker compose -p "$project" "$@"; }
trap 'compose down --volumes >&2' EXIT
compose up --detach >&2
address="$(compose port goodmem 8080)"
case "$address" in
  127.0.0.1:*) ;;
  *) echo 'Expected a fresh server bound to loopback' >&2; exit 1 ;;
esac
python3 benchmark.py "$@" --fixture-url "http://$address"
