#!/usr/bin/env bash
set -euo pipefail
# Downloads the official public Nexto policy weights from Rolv-Arild/Necto.
# License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)
# Source:  https://github.com/Rolv-Arild/Necto
# Note:    Weights are intentionally excluded from git; use for personal / non-commercial fine-tuning only.

OUT="${1:-models/nexto/nexto-model.pt}"
URL="https://github.com/Rolv-Arild/Necto/raw/master/rlbot-support/Nexto/nexto-model.pt"

mkdir -p "$(dirname "$OUT")"
if [ -f "$OUT" ] && [ -s "$OUT" ]; then
    echo "[download_nexto] Already present: $OUT ($(stat -c%s "$OUT") bytes)"
    exit 0
fi

echo "[download_nexto] Downloading Nexto weights from $URL ..."
curl -fsSL "$URL" -o "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
echo "[download_nexto] Saved $OUT ($(stat -c%s "$OUT") bytes)"
echo "[download_nexto] Attribution: Nexto by Rolv-Arild & RLGym community (CC BY-NC-SA 4.0)."
