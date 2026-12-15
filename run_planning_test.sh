#!/usr/bin/env bash
set -eo pipefail
PP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$PP_ROOT/run_control_demo.sh" --profile planning_commands --timeout 300 "$@"
