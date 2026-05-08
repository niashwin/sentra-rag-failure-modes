#!/usr/bin/env bash
# Reproduce every experiment in the Sentra "Geometry of Failure" report.
# Total wall time: ~6 minutes. Total API spend: ~$2.
set -euo pipefail

# Load .env if present
if [[ -f .env ]]; then
  set -a; source .env; set +a
fi

if [[ -z "${GEMINI_API_KEY:-}" || -z "${OPENAI_API_KEY:-}" ]]; then
  echo "ERROR: GEMINI_API_KEY and OPENAI_API_KEY must be set (see .env.example)." >&2
  exit 1
fi

export REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
echo "Repo root: $REPO_ROOT"

cd "$REPO_ROOT"

# Step 1: corpus is pre-shipped at data/corpus.json. Skipping unless missing.
if [[ ! -f data/corpus.json ]]; then
  echo "[1/6] Building 900-sentence corpus + DRM lists..."
  python3 scripts/01_build_corpus.py
fi

echo "[2/6] Geometry: text+image+audio+video embeddings, PR/ID/DRM (~3 min)"
python3 scripts/02_geometry_main.py

echo "[3/6] Geometry figures (fig1–fig4)"
python3 scripts/03_geometry_figures.py

echo "[4/6] Ebbinghaus v2 (random-distractor; the b≈0.12 baseline)"
python3 scripts/04_ebbinghaus_v2.py

echo "[5/6] RAG failure-mode battery F1–F8 (~2 min)"
python3 scripts/05_rag_failures.py

echo "[6/6] Failure-mode figures (figs A–D)"
python3 scripts/06_rag_failures_figures.py

echo
echo "Done. Outputs:"
echo "  results/results_geometry.json"
echo "  results/results_failures.json"
echo "  results/results_ebbinghaus.json"
echo "  figures/{fig1_spectrum,fig2_effective_dim,fig3_drm,fig4_subspace_overlap}.png"
echo "  figures/{fig_A_failures_summary,fig_B_forgetting,fig_C_threshold,fig_D_crossmodal}.png"
