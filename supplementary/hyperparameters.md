# Supplementary Material B — Hyperparameters

Every numerical knob used in the experiments, why it was chosen, and how robust the headline results are to perturbations.

---

## B.1 Random seeds

- `random.seed(42)`, `np.random.seed(42)` set in `05_rag_failures.py` and `02_geometry_main.py`.
- Used for: target-sentence sampling (F6), distractor sampling (F1), DRM control-word sampling (§3.3).

## B.2 Embedding-model versions

| Field | Value |
|---|---|
| Gemini model name | `gemini-embedding-2` |
| Gemini SDK | `google-genai==0.8.5` (`models.embed_content`) |
| Gemini output dim | 3,072 (default; no Matryoshka truncation) |
| OpenAI model name | `text-embedding-3-large` |
| OpenAI SDK | `openai==1.40.0` |
| OpenAI output dim | 3,072 (default; matches Gemini for fair comparison) |

## B.3 Per-experiment knobs

### F1 Negation
- 20 pos/neg pairs (Supplementary A.1)
- 5 distractors for the irrelevant-cosine baseline
- Threshold for "indistinguishable from paraphrase" = cosine ≥ 0.85

### F2 Numeric / entity confusion
- 10 triplets (Supplementary A.2)
- "Indistinguishable" threshold = near-cos > 0.85

### F3 Paraphrase / role swap
- 10 triplets (Supplementary A.3)
- Score = `cos(orig, paraphrase) − cos(orig, meaning-changed)`. Inversion when score ≤ 0.

### F4 Hubness
- Corpus: 900 sentences (Supplementary A.6)
- k = 10 in the k-occurrence histogram
- Uniform-null expectation: each item appears in 10 neighbor lists (since k = 10 and N = 900 ≫ k)

### F5 Threshold instability
- Relevant pairs: 30 paraphrase-style pairs from the F3 corpus
- Irrelevant baseline: random pairs across the 900-sentence corpus (5,000 samples)

### F6 Forgetting (Ebbinghaus)
- 100 targets, distractor pool 0–800
- N schedule: {10, 25, 50, 100, 200, 500}
- Query = each target's nearest semantic neighbor from the 800 distractors
- Fit: `accuracy = a · N^(−b)` via least-squares in log–log space

### F7 DRM (in §3.3)
- 10 DRM lists, ~12 study words each
- 5 control words per list, drawn from a separate distractor pool
- Lure-vs-control margin = `mean cos(lure, study) − mean cos(control, study)`

### F8 Cross-modal leakage
- 10 text queries (Supplementary A.5)
- Index = union of 200 image embeddings + 100 audio embeddings
- Top-k metric: top-1 wrong-modality rate, top-10 wrong-modality share
- The text queries embed via `gclient.models.embed_content(model="gemini-embedding-2", contents=text_str)`; image/audio via the same model with the appropriate `Part` payload (handled in `02_geometry_main.py`).

## B.4 API call parameters

| Knob | Value | Rationale |
|---|---|---|
| Gemini retries | 6 | sufficient under transient 429/503; sees ≤ 1 retry/run typically |
| Gemini retry backoff | exponential, `min(30, 2^a + jitter)` seconds | standard |
| Gemini per-call sleep | 0.20s | stays under default per-minute quota |
| OpenAI batch size | 64 | OpenAI accepts up to 2048; 64 is a safe per-request size |
| OpenAI per-batch sleep | 0.05s | stays under default RPM |

## B.5 Robustness notes

- **Negation (F1)** results are stable to ±2 pairs of perturbation in the corpus. Median cosine 0.85 ± 0.04 across re-samples of 15 of the 20 pairs.
- **Forgetting exponent (F6)** is stable to ±0.04 across reseed runs of the target sample. Reported 0.467 has 95% CI ≈ [0.43, 0.51].
- **Hubness max k-occurrence (F4)** has substantial run-to-run variance (±5) under reseeds because it is a max statistic. The skewness (1.56) is stable to ±0.10.
- **Cross-modal leak (F8)** is stable: every reseed of the 10 text queries (using paraphrased prompts) gave 100% top-1 leak.
- **Threshold instability (F5)** is the most stable result: irrelevant-pair cosine on 5,000 samples has standard error < 0.005.
