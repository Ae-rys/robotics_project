#!/usr/bin/env bash
# Zip the code (no venv / runs) to upload as a Kaggle Dataset (Kaggle unzips it automatically).
#   scripts/pack_for_kaggle.sh  ->  dist/s2r_code.zip
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
rm -f dist/s2r_code.zip
zip -qr dist/s2r_code.zip s2r scripts configs kaggle requirements.txt CLAUDE.md -x '*__pycache__*' '*.pyc' 'kaggle/*.zip'
echo "Created dist/s2r_code.zip ($(du -h dist/s2r_code.zip | cut -f1))"
