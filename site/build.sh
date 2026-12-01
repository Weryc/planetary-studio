#!/usr/bin/env bash
# Assembla il sito di GitHub Pages in una cartella (predefinita: _site):
# le pagine di site/ più gli screenshot di docs/screenshots e l'icona dell'app,
# così le immagini non sono duplicate nel repository.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$root/_site}"
rm -rf "$out"
mkdir -p "$out/img"
cp -R "$root/site/." "$out/"
rm -f "$out/build.sh"
cp "$root"/docs/screenshots/*.png "$out/img/"
cp "$root/packaging/icon_256.png" "$out/img/icon.png"
touch "$out/.nojekyll"
echo "sito pronto in $out"
