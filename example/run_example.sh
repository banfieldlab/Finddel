#!/bin/bash
# Run Finddel on the bundled example and compare the VCF with the simulated truth (README "Verify installation").
# Usage: bash example/run_example.sh [outdir=finddel_example] [threads=4]
# Takes about half a minute and less than 1 GB of memory. Nothing is written into example/.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-finddel_example}; T=${2:-4}
# the `finddel` command of an installed package, else the package of this checkout
if command -v finddel > /dev/null; then
  FINDDEL=(finddel)
else
  export PYTHONPATH="$(dirname "$HERE")${PYTHONPATH:+:$PYTHONPATH}"
  FINDDEL=(python -m finddel.cli)
fi
"${FINDDEL[@]}" run -r "$HERE/genome.fa" -q "$HERE/reads.fq.gz" -o "$OUT" -s example -t "$T"
echo
python "$HERE/check_example.py" "$OUT/example.finddel.vcf" "$HERE/truth.tsv"
