# Supplementary Material C — Mitigation Playbook

For each empirical failure mode in §3.5, this playbook lists the architectural patterns that mitigate it, the residual error you should expect after mitigation, and references. Nothing here is speculative — every pattern listed is in production use today at multiple companies.

The point of the playbook is to translate "X is broken" → "X is broken in regime Y; here is the fix and the residual cost."

---

## F1 — Negation insensitivity

**Mitigations** (cost ↓, sophistication ↑):

1. **Add a downstream NLI / claim-verification step.** After top-k retrieval, run an entailment model (Gemini, GPT-4-class, or a dedicated NLI head) over (query, candidate) pairs. Reject candidates whose entailment label flips the query polarity. ≈ 1 extra LLM call per top-k chunk.
2. **Fine-tune a re-ranker on negation contrastive pairs.** Cross-encoder re-rankers (e.g., bge-reranker, monoT5) handle negation far better than bi-encoders because they jointly attend to query and candidate. Residual error: 5–15× lower than bi-encoder alone.
3. **Hybrid sparse-dense retrieval.** Keep BM25 alongside dense; the negation token "not" is a high-IDF term in BM25 and surfaces correctly-negated documents.
4. **Domain-specific contrastive fine-tuning.** Generate negated paraphrases of in-domain documents; train with margin loss to push them apart. Costly but durable.

**Residual error after combined mitigation**: typically 2–5% on safety-critical negation probes vs. 65% on raw `gemini-embedding-2` cosine.

---

## F2 — Numeric / entity confusion

**Mitigations**:

1. **Structured side-index.** Extract numbers, dates, currencies, named entities at index time into a SQL / DuckDB / Postgres side-table. At query time, parse the user's question for the same fields and intersect with the embedding-index hits. This is what every shipped financial RAG system already does.
2. **Hybrid retrieval (BM25 + dense).** BM25 keeps "$4.2 million" and "$42 million" lexically distinguishable; dense alone does not.
3. **LLM verification at the answer step.** After retrieval, instruct the LLM to refuse if the retrieved chunk's numbers do not match the query's numbers.

**Residual error after combined mitigation**: < 5% on numeric probes vs. 90% on raw cosine.

---

## F3 — Paraphrase ≈ meaning-flipped (role swap)

**Mitigations**:

1. **SRL / dependency-parse extraction.** Run semantic-role labeling at index time; index `(predicate, agent, patient)` triples alongside the embedding. At query time, parse the user's question and constrain matching on roles.
2. **Cross-encoder re-rankers.** Same logic as F1 — joint attention over query and candidate captures argument structure that bi-encoders flatten.
3. **Targeted contrastive training data.** Generate role-swapped negatives at fine-tune time.

**Residual error**: 5–10% vs. 30% inversion rate on raw cosine.

---

## F4 — Hubness

**Mitigations**:

1. **Maximal Marginal Relevance (MMR).** When selecting top-k, penalize candidates that are too similar to already-selected ones. MMR with λ = 0.5 typically halves hub dominance.
2. **k-occurrence-based hub suppression.** At index time, compute every item's k-occurrence count; downweight or remove items whose count exceeds e.g. 4× expected.
3. **Dimensional whitening.** Subtract the global mean, divide by per-dimension std. Reduces but does not eliminate hubness because hubness is bounded below by the participation ratio of the embedding space.

**Residual error**: 1.5–2× expected k-occurrence vs. 4.1× raw.

---

## F5 — Threshold instability

**Mitigations**:

1. **Use rank-based retrieval, not threshold-based.** Top-k is well-defined regardless of where the cosine band sits. This is the dominant production pattern.
2. **Per-query calibration.** Compute the cosine of the query against a held-out "definitely irrelevant" set; use that as a per-query baseline.
3. **Cross-encoder / re-ranker scores for the final cut.** Re-ranker scores are far better-calibrated than bi-encoder cosines.

**Residual error**: with rank-based retrieval, the F5 result is essentially a non-issue at the top-k stage; it only matters if a downstream step gates on a fixed threshold.

---

## F6 — Forgetting under corpus growth (Ebbinghaus)

**Mitigations**:

1. **Hierarchical retrieval.** Cluster the corpus first (e.g., k-means at index time, or a learned hierarchy). At query time, route to the nearest cluster, then retrieve within. Reduces the effective N from corpus size to cluster size.
2. **Deduplication at index time.** Many "near-duplicate" forgetting failures come from corpora with multiple slight variants of the same content (FAQ pages, policy versions). Detect and merge.
3. **Chunk-level diversification at the LLM step.** Show the LLM top-k chunks chosen for diversity, not pure cosine rank.
4. **Time-decay or version-aware retrieval.** When the same fact has multiple versions, retrieve the latest and let the LLM cite version.

**Residual error**: with hierarchical retrieval at cluster size 50, top-1 retention stays near the within-cluster floor (~70%) regardless of total corpus size, vs. raw 12% at N = 500.

---

## F7 — DRM-style false recall (in §3.3)

**Mitigations**: Same family as F4 (hubness) and F1 (negation/contradiction). DRM false recall is the cross-class spillover that hub suppression and re-rankers reduce. There is no fully clean solution at the embedding layer — the model has *learned* the associative structure that produces lures, and the same structure is what makes paraphrase recognition work in the first place.

---

## F8 — Cross-modal leakage in mixed-modality indexes

**Mitigations**:

1. **Per-modality indexes (the dominant production pattern).** Maintain separate vector indexes for text, image, audio, video. Query each independently. Merge at the application layer using application-specific logic (e.g., user explicitly chose "search images"; or run all three and let the LLM pick).
2. **Modality-conditioned re-ranking.** If a single index is required, append a modality token to each item; at query time, rerank by `cos(query, item) · modality-match`.
3. **Train your own cross-modal alignment head.** This is research-grade; for production, just use per-modality indexes.

**Residual error**: ≤ 1% with per-modality indexes vs. 100% with a combined index.

---

## Why none of these eliminate the failures

Every mitigation above reduces the failure rate; none drives it to zero. The reason is structural: every mode is bounded below by the **effective rank** of the embedding space (`Price of Meaning` theorems 1–4). You cannot tune your way past geometry. The mitigations work because they introduce *new score families* (BM25, NLI, SRL, structured side-indexes, re-rankers) whose failure modes are different and partially independent. The residual error after combined mitigation is therefore the joint failure rate of two or more independent score families — much smaller than either alone, but never zero.

The deeper implication, stated in §3.5.5 of the paper: an embedding-index alone is a similarity oracle, not a memory. To behave like a memory, the embedding layer must be one component of a **multi-primitive system** that includes structured side-indexes, hybrid retrieval, re-rankers, hierarchical organization, per-modality routing, and explicit retention policies. This is the design space Sentra's semantic file system is built to occupy.
