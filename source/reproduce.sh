#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8
unset PYTHONOPTIMIZE
python3 -c 'import sys; assert sys.version_info >= (3,10) and __debug__; print(sys.version)'
run() { echo "Checking $1"; python3 -u "$1.py" > "$2.log"; tail -n 1 "$2.log"; }
run certify certificate
run chain_certificate chain_run
run mesh_verify mesh_run
run readout_certificate readout
run field_certificate field_cert
if [[ ${1:-} == --rational ]]; then echo 'Standard-library certificates passed'; exit 0; fi
python3 -c 'import numpy; print("NumPy",numpy.__version__)'
run verify verify
run quantum_check quantum
run check_v3 results
run independent independent
run independent_review_check review
run crosscheck crosscheck
run pulse_check pulse
run row_scan row_scan
bash figures.sh
for f in letter supplement; do
  for i in 1 2 3; do pdflatex -halt-on-error -interaction=nonstopmode "$f.tex" >"$f.build"; done
  if grep -E 'undefined references|undefined citations|undefined on input|multiply defined|Overfull|float is stuck|Deferred float stuck|^!' "$f.build"; then exit 1; fi
  grep -E 'Output written|Warning' "$f.build"
  pdfinfo "$f.pdf" | grep -E 'Pages:'
done
if command -v texcount >/dev/null; then texcount -inc -total letter.tex >wordcount.txt; fi
echo 'Reproduction passed'
