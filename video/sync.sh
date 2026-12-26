#!/bin/sh
# Copies the film into a Bloodshot checkout: ./sync.sh /path/to/bloodshot
set -eu
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1/art"
cp "$here"/art/* "$1/art/"
cp "$here/bluff.blood" "$1/src/examples/flagship/bluff.blood"
