#!/bin/zsh
# Screenshots the built page with headless Chrome: shot.sh WIDTH,HEIGHT OUT.png
P="${0:A:h}/../web/dist/index.html"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --user-data-dir="$(mktemp -d)" --hide-scrollbars --window-size=$1 --virtual-time-budget=6000 --screenshot="$2" "file://${P:A}" >/dev/null 2>&1 &
p=$!
for i in {1..25}; do sleep 1; [ -s "$2" ] && break; done
sleep 1; kill $p 2>/dev/null; ls "$2"
