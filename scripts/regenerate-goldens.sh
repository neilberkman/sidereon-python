#!/usr/bin/env bash
# Regenerate tests/fixtures/core_goldens.json and tests/fixtures/ppp_esbc.json
# with the engine revision pinned in the generators' manifests.
#
#     scripts/regenerate-goldens.sh [<core-fixtures>]
#
# <core-fixtures> is crates/sidereon-core/tests/fixtures of an engine checkout
# at that revision. Without it, the checkout Cargo made for the Git dependency
# is used. A published crate has no test fixtures, so a registry dependency
# needs the argument.
set -euo pipefail

core_fixtures=${1:-}
# A relative argument belongs to the caller's folder.
case $core_fixtures in
  "" | /*) ;;
  *) core_fixtures=$PWD/$core_fixtures ;;
esac
cd "$(dirname "$0")/.."

if [ -z "$core_fixtures" ]; then
  core_fixtures=$(
    cargo metadata --locked --format-version 1 \
      --manifest-path scripts/core_goldens/Cargo.toml |
      python3 -c '
import json, pathlib, sys
packages = json.load(sys.stdin)["packages"]
core = next(p for p in packages if p["name"] == "sidereon-core")
print(pathlib.Path(core["manifest_path"]).parent / "tests" / "fixtures")
'
  )
fi
if [ ! -d "$core_fixtures/sp3" ]; then
  echo "no engine fixtures in $core_fixtures" >&2
  exit 1
fi

cargo run --release --locked --manifest-path scripts/core_goldens/Cargo.toml -- \
  "$core_fixtures" tests/fixtures
cargo run --release --locked --manifest-path scripts/ppp_esbc_expected/Cargo.toml -- \
  tests/fixtures/ppp_esbc.json "$core_fixtures/sp3"
