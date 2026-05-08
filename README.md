<div align="center">

# The Geometry of Failure

### Empirical Failure Modes of `gemini-embedding-2` and What They Imply About RAG as Memory

**Anirudh Bharadwaj Vangara** · **Ashwin Gopinath**<sup>\*</sup>
[Sentra](https://sentra.app) · May 2026

<sup>\*</sup> Corresponding author — [ashwin@sentra.app](mailto:ashwin@sentra.app)

[![Paper](https://img.shields.io/badge/paper-PDF-1B474D?style=flat-square)](paper/Sentra_Geometry_of_Failure_2026.pdf)
[![License: MIT](https://img.shields.io/badge/license-MIT-20808D?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Reproducible](https://img.shields.io/badge/reproducible-%E2%89%886%20min%20%2F%20%E2%89%88%20%242-A84B2F?style=flat-square)](#quickstart)

<br/>

<img src="figures/fig_A_failures_summary.png" alt="Failure-mode summary across F1–F8 on gemini-embedding-2" width="780"/>

</div>

---

## TL;DR

We measure the geometry and failure modes of **`gemini-embedding-2`** — Google's May 2026 GA flagship natively-multimodal embedding model — and compare them to OpenAI's `text-embedding-3-large`. Across four modalities (text, image, audio, video) the model uses **0.6%–2.5%** of its nominal 3,072 dimensions: text participation ratio is 75, image 38, audio 18, video 23, and the cross-modal joint manifold collapses to a participation ratio of **17.9** — smaller than every individual modality.

On a curated battery of seven classical RAG failure modes (F1 negation, F2 numeric, F3 role-swap, F4 hubness, F5 threshold instability, F6 Ebbinghaus forgetting under near-semantic interference, F8 cross-modal leakage) **every mode reproduces on the flagship at quantifiable rates.**

| Headline finding | Number |
|---|---|
| Negation pairs at cosine ≥ paraphrase floor (0.85) | **65%** |
| Numeric/entity-swapped triplets indistinguishable from paraphrase | **90%** |
| Irrelevant-content cosine baseline (Gemini vs OpenAI) | **0.587** vs 0.081 |
| Forgetting exponent (Ebbinghaus law of *b* ≈ 0.5, within 7%) | **b = 0.467** |
| `text → image` queries that land on audio in a combined index | **100%** top-1 |

These are not refutations of any prior result — they are exactly what [Ansuini et al. (2019)](https://arxiv.org/abs/1905.12784), [Razzhigaev et al. (2023)](https://arxiv.org/abs/2311.05928), [Tsukagoshi & Sasano (2025)](https://arxiv.org/abs/2502.02013), and our own prior theoretical work (*Geometry of Forgetting* and *Price of Meaning*, 2026) predict. The contribution of this report is the first quantitative map of these predictions on a flagship multimodal model in production.

> **The right reading is not that the model is broken or that RAG does not work; it is that RAG is not memory** — it is a similarity-based knowledge oracle whose failure modes are structural inside pure-cosine retrieval and tractable outside it.

---

## Quickstart

End-to-end reproduction takes **≈ 6 minutes** of wall time and **≈ $2** of API credits.

```bash
git clone https://github.com/niashwin/sentra-rag-failure-modes.git
cd sentra-rag-failure-modes

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then paste in your GEMINI_API_KEY and OPENAI_API_KEY
bash run_all.sh
```

`run_all.sh` runs every experiment in order and regenerates all eight figures and all three result JSONs. ~$1.50 of the spend is Google Gemini, ~$0.50 is OpenAI.

### Reproducing one experiment at a time

```bash
make geometry      # §3.1–§3.3 — PR / intrinsic dim / DRM / subspace overlap
make ebbinghaus    # §3.4 — legacy random-distractor forgetting
make failures      # §3.5 — F1–F8 failure-mode battery (the headline numbers)
make figures       # regenerate every PNG from the JSON results
```

Each target is independent. `make failures` alone reproduces every claim in §3.5 of the paper.

---

## What is in this repo

```
sentra-rag-failure-modes/
├── paper/
│   └── Sentra_Geometry_of_Failure_2026.pdf   the report (21 pages, single column)
│
├── scripts/                                  reproducible pipeline (Python 3.11)
│   ├── 01_build_corpus.py                    builds 900-sentence text corpus + DRM lists
│   ├── 02_geometry_main.py                   embeds text+image+audio+video; PR / ID / DRM
│   ├── 03_geometry_figures.py                fig 1–4 (spectrum, eff dim, DRM, subspace)
│   ├── 04_ebbinghaus_v2.py                   legacy random-distractor forgetting probe
│   ├── 05_rag_failures.py                    F1–F8 failure-mode battery
│   └── 06_rag_failures_figures.py            figs A–D
│
├── data/
│   ├── corpus.json                           900-sentence text corpus + DRM lists
│   ├── images/                               200 Imagenette samples (10 classes × 20)
│   ├── audio/                                100 ESC-50 samples (10 classes × 10)
│   └── video/                                50 short MP4 clips
│
├── results/                                  pre-shipped JSON outputs (regenerable)
│   ├── results_geometry.json
│   ├── results_failures.json
│   └── results_ebbinghaus.json
│
├── figures/                                  pre-shipped PNGs (regenerable)
│   ├── fig1_spectrum.png … fig4_subspace_overlap.png
│   └── fig_A_failures_summary.png … fig_D_crossmodal.png
│
├── supplementary/
│   ├── probe_corpora.md                      full F1/F2/F3 probe sets, verbatim
│   ├── hyperparameters.md                    every numerical knob and why
│   ├── mitigation_playbook.md                F1–F8 → architectural fix
│   └── api_protocol.md                       exact API call patterns + retry logic
│
├── run_all.sh                                one-shot reproduction
├── Makefile                                  individual experiment targets
├── requirements.txt                          pinned versions (tested)
├── .env.example                              copy → .env, fill in API keys
├── LICENSE                                   MIT
├── CITATION.cff                              GitHub-renderable citation block
└── README.md
```

---

## API keys

You need two keys, both placed in a local `.env` file (copy from `.env.example`):

| Service | Env var | Cost (one full run) | Where to get it |
|---|---|---|---|
| Google Gemini | `GEMINI_API_KEY` | ≈ $1.50 | [ai.google.dev](https://ai.google.dev/) |
| OpenAI | `OPENAI_API_KEY` | ≈ $0.50 | [platform.openai.com](https://platform.openai.com/) |

Scripts read both via `os.environ`. **No keys are committed to this repo** — `.env` is in `.gitignore` and the `.env.example` template ships placeholders only.

---

## Failure modes catalogued (§3.5 of the paper)

| # | Mode | Probe | Headline result on flagship |
|---|---|---|---|
| F1 | Negation insensitivity | 20 positive/negative pairs | 65% at cos ≥ 0.85 (Gemini) vs 0% (OpenAI) |
| F2 | Numeric / entity confusion | 10 triplets | 90% indistinguishable from paraphrase |
| F3 | Paraphrase ≈ meaning-flipped | 10 role-swap triplets | margin +0.045 (30% inverted) |
| F4 | Hubness | 900-sentence k-occurrence | max 41 (4.1× expected) |
| F5 | Threshold instability | irrelevant-pair cosine | Gemini 0.587 vs OpenAI 0.081 |
| F6 | Forgetting (Ebbinghaus) | near-distractor protocol | b = 0.467 (Gemini), 0.504 (OpenAI) |
| F7 | DRM false recall | 10 DRM lists × 4 modalities | lure–control separation +0.110…+0.194 |
| F8 | Cross-modal leakage | text → image queries vs combined index | **100% top-1** leaked to audio |

A point-by-point mapping from each failure mode to its architectural mitigation is in [`supplementary/mitigation_playbook.md`](supplementary/mitigation_playbook.md).

---

## Pinned versions (tested)

- Python **3.11**
- `google-genai` 0.8.x
- `openai` 1.40.x
- `numpy` 1.26 · `scipy` 1.13 · `matplotlib` 3.8
- `pillow`, `librosa`, `imageio-ffmpeg` (for image / audio / video loading in step 02)

Exact versions are in `requirements.txt`.

---

## License

Released under the [MIT License](LICENSE) — code, data corpora, and the PDF report.

---

## Citing this work

```bibtex
@techreport{vangara_gopinath_2026_geometry_of_failure,
  author      = {Anirudh Bharadwaj Vangara and Ashwin Gopinath},
  title       = {The Geometry of Failure: Empirical Failure Modes of
                 gemini-embedding-2 and What They Imply About RAG as Memory},
  institution = {Sentra},
  year        = {2026},
  type        = {Technical Report},
  url         = {https://github.com/niashwin/sentra-rag-failure-modes},
}
```

A machine-readable [`CITATION.cff`](CITATION.cff) is also provided — GitHub will render a "Cite this repository" button on the right sidebar.

### Companion theory papers (cited throughout the report)

- **Barman, A.B.V. and Gopinath, A. (2026).** *The Geometry of Forgetting: Why Effective Dimensionality Governs Catastrophic Interference in Semantic Memory.* Sentra.
- **Barman, A.B.V. and Gopinath, A. (2026).** *The Price of Meaning: Why Every Semantic Memory System Forgets.* Sentra.

---

## About Sentra

At [Sentra](https://sentra.app) we are building what can only be described as a **company brain** — a shared intelligence and memory layer that sits across all communication channels, knowledge bases, and action / agent traces to understand how everyone in an organization actually works and how work actually gets done, constructing a living world model of the entire company in near real time. To do this we are developing **semantic file systems**: a proprietary filesystem-based approach that integrates knowledge-base ontology and semantics, supports multiple simultaneous points of view, and is designed to bypass the structural failure modes of embedding-based retrieval catalogued in this report.
