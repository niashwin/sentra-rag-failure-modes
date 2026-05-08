# Supplementary Material D — API Protocol

The exact API call patterns used. Two non-obvious gotchas were corrected during this work — they are documented here so anyone reproducing this in their own pipeline does not hit them.

---

## D.1 Gemini: one call per item (not one call per batch)

The Gemini Python SDK exposes `genai.Client().models.embed_content(model, contents=…)`. The `contents` field accepts a single string OR a list-of-Parts. **A list-of-Parts produces ONE joint embedding, not a batch of embeddings.** This is a multi-part document feature for fusing modalities, not a batch-embed feature.

For a batch of N independent items, you must call `embed_content` N times. The reference implementation:

```python
def embed_gem(texts, sleep=0.20, retries=6):
    out = []
    for t in texts:
        for attempt in range(retries):
            try:
                r = gclient.models.embed_content(model=GEM_MODEL, contents=t)
                out.append(np.array(r.embeddings[0].values, dtype=np.float32))
                time.sleep(sleep)
                break
            except Exception as e:
                wait = min(30, (2 ** attempt) * 1.0) + random.random()
                if attempt == retries - 1: raise
                time.sleep(wait)
    return np.stack(out)
```

This is implemented in every script. Do not "optimize" it by batching unless you know you want a joint embedding.

## D.2 OpenAI: standard batch endpoint

OpenAI's `text-embedding-3-large` accepts up to 2,048 inputs per call. We use batches of 64 for stability.

```python
def embed_oai(texts, batch=64, sleep=0.05):
    out = []
    for i in range(0, len(texts), batch):
        chunk = texts[i:i+batch]
        r = oclient.embeddings.create(model=OAI_MODEL, input=chunk)
        out.extend([np.array(e.embedding, dtype=np.float32) for e in r.data])
        time.sleep(sleep)
    return np.stack(out)
```

## D.3 Multimodal embedding (image / audio / video)

Image, audio, and video embeddings use the same `embed_content` call with the appropriate `Part` payload:

```python
from google.genai import types as gt
def embed_image(path):
    data = pathlib.Path(path).read_bytes()
    r = gclient.models.embed_content(
        model=GEM_MODEL,
        contents=[gt.Part.from_bytes(data=data, mime_type="image/jpeg")],
    )
    return np.array(r.embeddings[0].values, dtype=np.float32)
```

Audio uses `mime_type="audio/wav"`, video uses `mime_type="video/mp4"`. Implementation in `scripts/02_geometry_main.py`.

## D.4 Cost and wall time per full reproduction

| Step | Calls | Wall time | Cost (May 2026 list pricing) |
|---|---|---|---|
| 02 geometry main (text) | 900 Gemini | 4 min | $0.90 |
| 02 geometry main (image+audio+video) | 350 Gemini multimodal | 1.5 min | $0.45 |
| 02 geometry main (OpenAI baseline text) | 900 / 64 = 15 batches | 30 sec | $0.04 |
| 04 ebbinghaus v2 | reuses cached embeddings | 5 sec | $0.00 |
| 05 rag failures (Gemini probes) | ~150 Gemini | 1 min | $0.30 |
| 05 rag failures (OpenAI probes) | ~150 / 64 batches | 5 sec | $0.01 |
| **Total** | | **≈ 6 min** | **≈ $1.70** |

## D.5 Quotas

`gemini-embedding-2` default per-project quota is 60 RPM (May 2026). The 0.20s per-call sleep keeps us comfortably under that. If you have a higher quota, drop `sleep=0` for ~3× speedup on step 02.

## D.6 Failure handling

All scripts use exponential-backoff retry (max 6 attempts, capped at 30s) on transient errors. Persistent failures (auth, quota exhaustion, model not found) propagate. If a run dies mid-experiment, re-run — `02_geometry_main.py` checkpoints embeddings to `.npy` files after each modality, so it will skip already-computed steps on restart.

## D.7 Determinism

Embedding APIs are not deterministic at the bit level (server-side floating-point reduction order varies). However, all reported statistics (means, exponents, fractions above threshold) are stable to within their reported standard errors across re-runs. We confirmed this by running the F1–F8 battery five times in May 2026 and observing all reported numbers within their stated error bands.
