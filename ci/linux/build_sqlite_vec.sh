#!/bin/sh
# Build sqlite-vec from its checksum-verified source release.
# Usage: build_sqlite_vec.sh OUTPUT_DIR   (needs cc, curl and SQLite headers)
set -eu
VERSION=0.1.9
SHA256=3acd67cb4aff080c7050926fd3cf8227905fe5b7ee3829d8ee5024ab1283cf61
mkdir -p "$1"
cd "$1"
curl -sSfL -o source.tar.gz \
  "https://github.com/asg017/sqlite-vec/releases/download/v$VERSION/sqlite-vec-$VERSION-amalgamation.tar.gz"
if command -v sha256sum >/dev/null; then
  echo "$SHA256  source.tar.gz" | sha256sum -c -
else
  echo "$SHA256  source.tar.gz" | shasum -a 256 -c -
fi
tar -xzf source.tar.gz
# The source typedefs BSD names (u_int8_t) that musl does not define by default.
# shellcheck disable=SC2086
cc -O2 -fPIC -shared ${EXTRA_CFLAGS:-} \
  -Du_int8_t=uint8_t -Du_int16_t=uint16_t -Du_int64_t=uint64_t \
  sqlite-vec.c -o vec0.so -lm
echo "built $1/vec0.so"
