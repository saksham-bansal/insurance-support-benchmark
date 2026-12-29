#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
# Explicit staging keeps generated files and local credentials out of commits.
git diff --cached --check
if ! git diff --cached --quiet; then git commit -m "${1:?supply commit message}"; fi
git push origin HEAD:main
test "$(git rev-parse HEAD)" = "$(git ls-remote origin refs/heads/main | cut -f1)"
echo "Verified remote $(git rev-parse --short HEAD)"
