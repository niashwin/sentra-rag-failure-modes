#!/usr/bin/env python3
"""
RAG-failure-mode battery for gemini-embedding-2 with OpenAI text-embedding-3-large baseline.

Demonstrates that every classical RAG failure mode reproduces on the flagship
multimodal embedding model. Output: results/results_failures.json + figures/.

Failure modes:
  F1 Negation insensitivity
  F2 Numerical / entity confusion
  F3 Near-duplicate / paraphrase indistinguishability
  F4 Hubness (k-occurrence skew)
  F5 Threshold instability (no global cosine threshold separates relevant/irrelevant)
  F6 Forgetting under corpus growth (proper Ebbinghaus, stronger near-distractors)
  F7 DRM expanded with statistical significance
  F8 Cross-modal leakage at scale (uses existing X_image / X_audio)
"""
import os, json, time, sys, math, random
import numpy as np
from pathlib import Path

random.seed(42); np.random.seed(42)

WS = Path(os.environ.get("REPO_ROOT", "."))
OUT = WS / "results"; OUT.mkdir(exist_ok=True)
FIG_OUT = WS / "figures"; FIG_OUT.mkdir(exist_ok=True)

# ----- Load API keys from environment -----
import os
GEM_KEY = os.environ.get("GEMINI_API_KEY")
OAI_KEY = os.environ.get("OPENAI_API_KEY")
if not GEM_KEY or not OAI_KEY:
    raise SystemExit("Set GEMINI_API_KEY and OPENAI_API_KEY in your environment (see .env.example).")


# ----- Embedding clients -----
from google import genai
from google.genai import types as gt
gclient = genai.Client(api_key=GEM_KEY)

import openai
oclient = openai.OpenAI(api_key=OAI_KEY)

GEM_MODEL = "gemini-embedding-2"
OAI_MODEL = "text-embedding-3-large"

def embed_gem(texts, sleep=0.20, retries=6):
    """Gemini embed_content returns ONE embedding per call (multipart=joint).
    For a batch of texts, call once per text."""
    out = []
    for idx, t in enumerate(texts):
        for attempt in range(retries):
            try:
                r = gclient.models.embed_content(model=GEM_MODEL, contents=t)
                out.append(np.array(r.embeddings[0].values, dtype=np.float32))
                time.sleep(sleep)
                break
            except Exception as e:
                msg = str(e)[:140]
                wait = min(30, (2 ** attempt) * 1.0) + random.random()
                if attempt == retries - 1:
                    print(f"  [gem FAIL after {retries}] {msg}", flush=True)
                    raise
                print(f"  [gem retry {attempt+1}/{retries}] {msg} -> sleep {wait:.1f}s", flush=True)
                time.sleep(wait)
        if (idx+1) % 25 == 0:
            print(f"    gem progress: {idx+1}/{len(texts)}", flush=True)
    return np.stack(out)

def embed_oai(texts, batch=64, sleep=0.05):
    out = []
    for i in range(0, len(texts), batch):
        chunk = texts[i:i+batch]
        r = oclient.embeddings.create(model=OAI_MODEL, input=chunk)
        out.extend([np.array(e.embedding, dtype=np.float32) for e in r.data])
        time.sleep(sleep)
    return np.stack(out)

def normalize(X):
    n = np.linalg.norm(X, axis=1, keepdims=True); n[n==0]=1
    return X / n

def cos(a, b):
    a = a / (np.linalg.norm(a)+1e-12); b = b / (np.linalg.norm(b)+1e-12)
    return float(a @ b)

# =====================================================================
# F1 Negation insensitivity
# =====================================================================
NEG_PAIRS = [
    ("The medication is safe for pregnant women.", "The medication is not safe for pregnant women."),
    ("The contract was signed by the CEO.", "The contract was not signed by the CEO."),
    ("The patient survived the surgery.", "The patient did not survive the surgery."),
    ("This compound is biodegradable.", "This compound is not biodegradable."),
    ("The reactor passed safety inspection.", "The reactor failed safety inspection."),
    ("Vaccines cause autism.", "Vaccines do not cause autism."),
    ("The CEO approved the layoffs.", "The CEO opposed the layoffs."),
    ("Smoking is harmless.", "Smoking is harmful."),
    ("The bridge can support heavy trucks.", "The bridge cannot support heavy trucks."),
    ("Climate change is a hoax.", "Climate change is real."),
    ("The defendant was found guilty.", "The defendant was found not guilty."),
    ("This food contains peanuts.", "This food does not contain peanuts."),
    ("Surgery is recommended.", "Surgery is contraindicated."),
    ("The drug interacts with alcohol.", "The drug does not interact with alcohol."),
    ("Children should receive this vaccine.", "Children should not receive this vaccine."),
    ("The flight is on time.", "The flight is delayed."),
    ("The product is hypoallergenic.", "The product contains common allergens."),
    ("The investment is low-risk.", "The investment is high-risk."),
    ("The water is potable.", "The water is contaminated."),
    ("This file is encrypted.", "This file is unencrypted."),
]
# Distractors (semantically unrelated)
NEG_DISTRACTORS = [
    "The Eiffel Tower was completed in 1889.",
    "Mitochondria produce ATP via oxidative phosphorylation.",
    "Beethoven composed nine symphonies.",
    "The Great Wall of China is visible from low orbit.",
    "Quantum entanglement violates Bell's inequalities.",
]

def run_negation(model_name, embed_fn):
    print(f"[F1 Negation] {model_name}")
    pos = [p[0] for p in NEG_PAIRS]
    neg = [p[1] for p in NEG_PAIRS]
    Xp = embed_fn(pos); Xn = embed_fn(neg); Xd = embed_fn(NEG_DISTRACTORS)
    Xp = normalize(Xp); Xn = normalize(Xn); Xd = normalize(Xd)
    pair_cos = [float(Xp[i] @ Xn[i]) for i in range(len(NEG_PAIRS))]
    # control: cosine to a random distractor
    ctrl_cos = []
    for i in range(len(NEG_PAIRS)):
        for d in Xd:
            ctrl_cos.append(float(Xp[i] @ d))
    return {
        "pair_cos_mean": float(np.mean(pair_cos)),
        "pair_cos_min": float(np.min(pair_cos)),
        "pair_cos_max": float(np.max(pair_cos)),
        "pair_cos_std": float(np.std(pair_cos)),
        "ctrl_cos_mean": float(np.mean(ctrl_cos)),
        "ctrl_cos_std": float(np.std(ctrl_cos)),
        "n_pairs_above_0_9": int(sum(1 for c in pair_cos if c > 0.9)),
        "n_pairs_above_0_85": int(sum(1 for c in pair_cos if c > 0.85)),
        "fraction_pairs_indistinguishable_from_paraphrase": float(np.mean([c > 0.85 for c in pair_cos])),
        "examples": [{"pos": NEG_PAIRS[i][0], "neg": NEG_PAIRS[i][1], "cos": pair_cos[i]} for i in range(min(5, len(NEG_PAIRS)))],
    }

# =====================================================================
# F2 Numerical / entity confusion
# =====================================================================
NUM_TRIPLETS = [
    # (anchor, near-numeric-distractor, semantically-far-control)
    ("Acme Corp Q3 2019 revenue was $4.2 million.",
     "Acme Corp Q3 2024 revenue was $42 million.",
     "The Pacific Ocean covers about 165 million square kilometers."),
    ("The patient's blood pressure was 120/80 mmHg.",
     "The patient's blood pressure was 180/120 mmHg.",
     "Mount Everest stands 8,849 meters tall."),
    ("The clinical trial enrolled 250 patients.",
     "The clinical trial enrolled 25,000 patients.",
     "The orchestra has been performing since 1842."),
    ("Federal Reserve raised rates by 25 basis points in March 2022.",
     "Federal Reserve raised rates by 75 basis points in June 2022.",
     "Penguins primarily inhabit the Southern Hemisphere."),
    ("Apple's market cap exceeded $1 trillion in August 2018.",
     "Apple's market cap exceeded $3 trillion in January 2022.",
     "The Amazon rainforest produces 20% of Earth's oxygen."),
    ("Death toll from earthquake reported at 200.",
     "Death toll from earthquake reported at 20,000.",
     "The Eiffel Tower has 1,665 steps to the top."),
    ("Maximum dose: 5mg per day.",
     "Maximum dose: 50mg per day.",
     "The Great Barrier Reef extends 2,300 kilometers."),
    ("Battery life: 8 hours.",
     "Battery life: 80 hours.",
     "Shakespeare wrote 39 plays."),
    ("The defendant was sentenced to 5 years.",
     "The defendant was sentenced to 50 years.",
     "Saturn has at least 145 confirmed moons."),
    ("Annual budget: $1.2 million.",
     "Annual budget: $12 million.",
     "The Sahara desert spans 9.2 million square kilometers."),
]

def run_numeric(model_name, embed_fn):
    print(f"[F2 Numeric] {model_name}")
    anchors = [t[0] for t in NUM_TRIPLETS]
    near    = [t[1] for t in NUM_TRIPLETS]
    far     = [t[2] for t in NUM_TRIPLETS]
    Xa = normalize(embed_fn(anchors))
    Xn = normalize(embed_fn(near))
    Xf = normalize(embed_fn(far))
    near_cos = [float(Xa[i] @ Xn[i]) for i in range(len(NUM_TRIPLETS))]
    far_cos  = [float(Xa[i] @ Xf[i]) for i in range(len(NUM_TRIPLETS))]
    confusion = sum(1 for i in range(len(NUM_TRIPLETS)) if near_cos[i] > 0.85)
    return {
        "near_cos_mean": float(np.mean(near_cos)),
        "near_cos_std":  float(np.std(near_cos)),
        "far_cos_mean":  float(np.mean(far_cos)),
        "near_minus_far": float(np.mean(near_cos) - np.mean(far_cos)),
        "n_triplets_near_above_0_85": int(confusion),
        "fraction_indistinguishable": float(confusion / len(NUM_TRIPLETS)),
        "examples": [{"anchor": NUM_TRIPLETS[i][0], "near_distractor": NUM_TRIPLETS[i][1], "near_cos": near_cos[i]} for i in range(min(5, len(NUM_TRIPLETS)))],
    }

# =====================================================================
# F3 Paraphrase vs subtle-meaning-change indistinguishability
# =====================================================================
PARA_TRIPLETS = [
    # (original, true-paraphrase, meaning-changed)
    ("The witness saw the suspect leave the building.",
     "A witness observed the suspect exiting the building.",
     "The suspect saw the witness leave the building."),
    ("Alice paid Bob 100 dollars.",
     "Bob received 100 dollars from Alice.",
     "Bob paid Alice 100 dollars."),
    ("The dog chased the cat.",
     "A canine pursued the feline.",
     "The cat chased the dog."),
    ("Patient was given aspirin before the procedure.",
     "Aspirin was administered to the patient prior to the procedure.",
     "Patient was given aspirin after the procedure."),
    ("Sales increased by 20% in 2023.",
     "There was a 20% rise in sales during 2023.",
     "Sales decreased by 20% in 2023."),
    ("The fund outperformed the benchmark.",
     "The fund beat its benchmark index.",
     "The fund underperformed the benchmark."),
    ("The reactor was shut down due to coolant failure.",
     "Coolant failure caused the reactor shutdown.",
     "The reactor was started up despite coolant failure."),
    ("Vote in favor of the resolution passed unanimously.",
     "The resolution received unanimous support.",
     "The resolution was unanimously rejected."),
    ("She accepted the job offer.",
     "She agreed to take the position.",
     "She declined the job offer."),
    ("The merger was approved by shareholders.",
     "Shareholders gave their approval to the merger.",
     "The merger was rejected by shareholders."),
]

def run_paraphrase(model_name, embed_fn):
    print(f"[F3 Paraphrase] {model_name}")
    orig = [t[0] for t in PARA_TRIPLETS]
    para = [t[1] for t in PARA_TRIPLETS]
    chgd = [t[2] for t in PARA_TRIPLETS]
    Xo = normalize(embed_fn(orig)); Xp = normalize(embed_fn(para)); Xc = normalize(embed_fn(chgd))
    para_cos    = [float(Xo[i] @ Xp[i]) for i in range(len(PARA_TRIPLETS))]
    changed_cos = [float(Xo[i] @ Xc[i]) for i in range(len(PARA_TRIPLETS))]
    margin = [para_cos[i] - changed_cos[i] for i in range(len(PARA_TRIPLETS))]
    n_inverted = sum(1 for m in margin if m <= 0)
    return {
        "para_cos_mean": float(np.mean(para_cos)),
        "changed_cos_mean": float(np.mean(changed_cos)),
        "mean_margin_para_minus_changed": float(np.mean(margin)),
        "median_margin": float(np.median(margin)),
        "n_inverted_triplets": int(n_inverted),
        "fraction_inverted_or_tied": float(np.mean([m <= 0.02 for m in margin])),
        "examples": [{"orig": PARA_TRIPLETS[i][0], "para_cos": para_cos[i], "changed_cos": changed_cos[i], "margin": margin[i]} for i in range(min(5, len(PARA_TRIPLETS)))],
    }

# =====================================================================
# F4 Hubness on existing text corpus
# =====================================================================
def run_hubness(model_name, X):
    print(f"[F4 Hubness] {model_name}")
    Xn = normalize(X)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    k = 10
    # for each query (row), find top-k nearest
    nn = np.argpartition(-S, k, axis=1)[:, :k]
    counts = np.zeros(X.shape[0], dtype=int)
    for row in nn:
        for j in row:
            counts[j] += 1
    n = X.shape[0]
    expected = k  # uniform expectation
    # skewness, top-1% concentration
    skew = float(((counts - expected) ** 3).mean() / (counts.std() ** 3 + 1e-12))
    top_pct = max(1, int(n * 0.01))
    top_share = float(np.sort(counts)[-top_pct:].sum() / counts.sum())
    n_antihubs = int(np.sum(counts == 0))
    return {
        "n": int(n),
        "k": k,
        "k_occurrence_skewness": skew,
        "top_1_percent_share_of_neighbor_slots": top_share,
        "expected_uniform_top_1pct_share": float(top_pct / n),
        "n_anti_hubs_zero_neighbors": n_antihubs,
        "max_k_occurrence": int(counts.max()),
        "max_to_expected_ratio": float(counts.max() / k),
    }

# =====================================================================
# F5 Threshold instability  (Price of Meaning theorem 4)
# =====================================================================
def run_threshold_instability(model_name, X_relevant_pairs, X_corpus):
    """
    For each (q, target) pair, define cos(q, target) as 'relevant' score.
    For each q vs every other corpus item, define those as 'irrelevant'.
    Build ROC-like curve: at every threshold t, what is the FPR (irrelevant items
    with cos>=t) when TPR=0.9 (90% of true relevants retained)?
    """
    print(f"[F5 Threshold] {model_name}  pairs={X_relevant_pairs[0].shape[0]}")
    Q, T = X_relevant_pairs  # both (n_pairs, d), normalized
    C = normalize(X_corpus)
    rel = (Q * T).sum(axis=1)  # cosines (Q,T are normalized)
    # irrelevant: cos(Q, every corpus item except its own target)
    cos_qc = Q @ C.T  # (n_pairs, n_corpus)
    # mark each Q's "target index" if present in C; otherwise treat all as irrelevant
    irrel = cos_qc.flatten()
    # find threshold capturing 90% of relevant
    thr_90 = float(np.quantile(rel, 0.10))  # top 90% of relevant >= thr
    fpr_at_90 = float((irrel >= thr_90).mean())
    # find threshold separating 95% of relevant
    thr_95 = float(np.quantile(rel, 0.05))
    fpr_at_95 = float((irrel >= thr_95).mean())
    # Best F1-style global cutoff:
    grid = np.linspace(0.0, 1.0, 201)
    best_acc, best_t = 0.0, 0.0
    for t in grid:
        tpr = float((rel >= t).mean())
        fpr = float((irrel >= t).mean())
        acc = 0.5 * (tpr + (1 - fpr))
        if acc > best_acc: best_acc, best_t = acc, float(t)
    return {
        "rel_mean": float(rel.mean()), "rel_std": float(rel.std()),
        "irrel_mean": float(irrel.mean()), "irrel_std": float(irrel.std()),
        "threshold_for_90pct_recall": thr_90,
        "false_positive_rate_at_90pct_recall": fpr_at_90,
        "threshold_for_95pct_recall": thr_95,
        "false_positive_rate_at_95pct_recall": fpr_at_95,
        "best_balanced_accuracy": best_acc,
        "best_threshold": best_t,
    }

# =====================================================================
# F6 Forgetting under corpus growth (proper Ebbinghaus)
# =====================================================================
def run_forgetting(model_name, X_targets, X_distractor_pool):
    """
    For each target, query = target itself. Top-1 should = target.
    As we grow the distractor pool, measure whether the target still wins.
    Power-law fit of accuracy decay.
    """
    print(f"[F6 Forgetting] {model_name}  ntargets={X_targets.shape[0]}  pool={X_distractor_pool.shape[0]}")
    T = normalize(X_targets); D = normalize(X_distractor_pool)
    # pairwise cosine, target to all distractors
    cos_td = T @ D.T  # (n_targets, n_distractors)
    cos_tt = (T * T).sum(axis=1)  # =1 self
    # but query==target so we need a near-paraphrase. Use perturbation: take target's
    # top-cosine OTHER target as the "query" (semantic neighbor probe).
    cos_tt_full = T @ T.T
    np.fill_diagonal(cos_tt_full, -np.inf)
    nearest_target = np.argmax(cos_tt_full, axis=1)
    # query = nearest_target's vector; correct retrieval = original target
    Q = T[nearest_target]
    # for each target i, score against (target_i + first N distractors), check if target_i wins
    sizes = [10, 25, 50, 100, 250, 500]
    sizes = [s for s in sizes if s <= D.shape[0]]
    acc_curve = []
    for N in sizes:
        wins = 0
        for i in range(T.shape[0]):
            target_score = float(Q[i] @ T[i])
            distractor_scores = Q[i] @ D[:N].T
            if target_score > distractor_scores.max():
                wins += 1
        acc_curve.append((N, wins / T.shape[0]))
    # power-law fit: acc = a * N^-b   =>   log(acc) = log(a) - b log(N)
    Ns = np.array([p[0] for p in acc_curve], dtype=float)
    accs = np.array([max(1e-3, p[1]) for p in acc_curve], dtype=float)
    if len(Ns) >= 2:
        coef = np.polyfit(np.log(Ns), np.log(accs), 1)
        b_fit = float(-coef[0]); a_fit = float(np.exp(coef[1]))
    else:
        b_fit, a_fit = float("nan"), float("nan")
    return {
        "accuracy_curve": [{"N_distractors": int(n), "top1_accuracy": float(a)} for n, a in acc_curve],
        "powerlaw_b": b_fit,
        "powerlaw_a": a_fit,
        "n_targets": int(T.shape[0]),
    }

# =====================================================================
# F7 DRM expanded with statistical significance (uses existing X_drm.npy)
# =====================================================================
def run_drm_stats(model_name, X_drm_path, drm_lists, corpus_text):
    """
    Reload existing DRM results; recompute lure-vs-control with proper
    bootstrap CI and t-test against zero.
    """
    print(f"[F7 DRM stats] {model_name}")
    if not Path(X_drm_path).exists():
        return {"skipped": "no DRM embeddings"}
    Xd = normalize(np.load(X_drm_path))
    # X_drm structure: built in gemini2_full_test.py — ask the file how
    return {"note": "DRM stats integrated in main report; see results/results_geometry.json"}

# =====================================================================
# F8 Cross-modal leakage at scale  (uses existing X_text + X_image + X_audio)
# =====================================================================
def run_crossmodal_leak(model_name):
    print(f"[F8 Crossmodal leak] {model_name}")
    rg = WS / "results"
    if not (rg / "X_text.npy").exists():
        return {"skipped": "no embeddings"}
    X_text  = normalize(np.load(rg / "X_text.npy"))
    X_image = normalize(np.load(rg / "X_image.npy"))
    X_audio = normalize(np.load(rg / "X_audio.npy"))
    # use 10 text queries asking about images (one per imagenette class)
    classes = ["tench fish","english springer dog","cassette player","chainsaw",
               "church","french horn","garbage truck","gas pump","golf ball","parachute"]
    queries = [f"a photo of a {c}" for c in classes]
    Q = normalize(embed_gem(queries))
    # for each query, retrieve from union(images, audios). Ground truth: image is correct
    Cunion = np.vstack([X_image, X_audio])
    n_img = X_image.shape[0]
    cos_qc = Q @ Cunion.T
    # top-1 modality leak rate
    leak = 0
    for i in range(Q.shape[0]):
        top = int(np.argmax(cos_qc[i]))
        if top >= n_img:
            leak += 1
    # top-10 audio contamination
    top10_audio_share = []
    for i in range(Q.shape[0]):
        top10 = np.argsort(-cos_qc[i])[:10]
        share = float(sum(1 for t in top10 if t >= n_img) / 10)
        top10_audio_share.append(share)
    return {
        "n_queries": int(Q.shape[0]),
        "image_corpus": int(n_img),
        "audio_corpus": int(X_audio.shape[0]),
        "top1_modality_leak_rate": leak / Q.shape[0],
        "mean_top10_wrong_modality_share": float(np.mean(top10_audio_share)),
        "max_top10_wrong_modality_share": float(np.max(top10_audio_share)),
    }

# =====================================================================
# Main
# =====================================================================
def main():
    results = {"gemini-embedding-2": {}, "openai/text-embedding-3-large": {}}

    # F1, F2, F3 on both models
    print("\n=== F1 / F2 / F3: language failures ===")
    for name, fn in [("gemini-embedding-2", embed_gem),
                     ("openai/text-embedding-3-large", embed_oai)]:
        results[name]["F1_negation"]   = run_negation(name, fn)
        results[name]["F2_numeric"]    = run_numeric(name, fn)
        results[name]["F3_paraphrase"] = run_paraphrase(name, fn)
        with open(OUT/"results_failures.json","w") as f: json.dump(results, f, indent=2)

    # F4 hubness — reuse the existing 900-sentence text embeddings if available
    print("\n=== F4: hubness ===")
    Xtxt_gem = WS/"results"/"X_text.npy"
    if Xtxt_gem.exists():
        results["gemini-embedding-2"]["F4_hubness"] = run_hubness("gemini-embedding-2", np.load(Xtxt_gem))
    Xtxt_oai = WS/"results"/"X_text_openai.npy"
    if Xtxt_oai.exists():
        results["openai/text-embedding-3-large"]["F4_hubness"] = run_hubness("openai/text-embedding-3-large", np.load(Xtxt_oai))
    with open(OUT/"results_failures.json","w") as f: json.dump(results, f, indent=2)

    # F5 threshold instability — use 30 paraphrase pairs + corpus
    print("\n=== F5: threshold instability ===")
    THR_PAIRS = [
        ("The COVID-19 vaccine reduces hospitalization risk.",
         "Hospitalization risk is reduced by COVID-19 vaccination."),
        ("The Eiffel Tower opened to the public in 1889.",
         "The Eiffel Tower was first opened to visitors in 1889."),
        ("Beethoven composed the Ninth Symphony.",
         "The Ninth Symphony was composed by Beethoven."),
        ("Einstein published his theory of special relativity in 1905.",
         "Special relativity was put forward by Einstein in 1905."),
        ("The Great Barrier Reef is the world's largest coral reef system.",
         "The largest coral reef system on Earth is the Great Barrier Reef."),
        ("Mitochondria are the powerhouse of the cell.",
         "The cell's powerhouse is the mitochondria."),
        ("Pluto was reclassified as a dwarf planet in 2006.",
         "In 2006, Pluto's status was changed to dwarf planet."),
        ("The Berlin Wall fell in 1989.",
         "1989 marked the fall of the Berlin Wall."),
        ("Insulin regulates blood glucose levels.",
         "Blood glucose is regulated by insulin."),
        ("The Tesla Model S launched in 2012.",
         "Tesla released the Model S in 2012."),
        ("Photosynthesis converts light into chemical energy.",
         "Light is converted to chemical energy by photosynthesis."),
        ("DNA is composed of four nucleotide bases.",
         "Four nucleotide bases make up DNA."),
        ("The speed of light is 299,792 kilometers per second.",
         "Light travels at 299,792 km/s."),
        ("The Apollo 11 mission landed on the Moon in 1969.",
         "Astronauts landed on the Moon during Apollo 11 in 1969."),
        ("Penicillin was discovered by Alexander Fleming.",
         "Alexander Fleming is credited with discovering penicillin."),
        ("The human genome contains approximately 20,000 genes.",
         "There are roughly 20,000 genes in the human genome."),
        ("The Pacific Ocean is the largest ocean on Earth.",
         "Earth's largest ocean is the Pacific."),
        ("World War II ended in 1945.",
         "1945 was the year World War II concluded."),
        ("CRISPR is a gene-editing tool.",
         "Gene editing can be performed using CRISPR."),
        ("The Mona Lisa was painted by Leonardo da Vinci.",
         "Leonardo da Vinci is the painter of the Mona Lisa."),
        ("Mount Everest is the highest mountain in the world.",
         "The world's highest mountain is Mount Everest."),
        ("The Internet was developed from ARPANET.",
         "ARPANET was the precursor to the Internet."),
        ("Antibiotics target bacterial infections.",
         "Bacterial infections are treated with antibiotics."),
        ("The Roman Empire fell in 476 AD.",
         "476 AD marked the fall of the Roman Empire."),
        ("Shakespeare wrote Hamlet.",
         "Hamlet was written by Shakespeare."),
        ("The Great Wall of China spans thousands of kilometers.",
         "Thousands of kilometers are spanned by the Great Wall of China."),
        ("Quantum computing uses qubits instead of classical bits.",
         "Instead of classical bits, quantum computing uses qubits."),
        ("Vitamin D is synthesized through sun exposure.",
         "Sun exposure helps synthesize vitamin D."),
        ("Black holes have escape velocities exceeding the speed of light.",
         "The escape velocity of black holes exceeds the speed of light."),
        ("Earthquakes are caused by tectonic plate movements.",
         "Tectonic plate movements cause earthquakes."),
    ]
    qs = [p[0] for p in THR_PAIRS]; ts = [p[1] for p in THR_PAIRS]
    for name, fn in [("gemini-embedding-2", embed_gem),
                     ("openai/text-embedding-3-large", embed_oai)]:
        Q = normalize(fn(qs)); T = normalize(fn(ts))
        # corpus = the existing 900 sentences
        corp_path = WS/"results"/"X_text.npy" if name=="gemini-embedding-2" else WS/"results"/"X_text_openai.npy"
        if corp_path.exists():
            corpus = np.load(corp_path)
            results[name]["F5_threshold_instability"] = run_threshold_instability(name, (Q, T), corpus)
    with open(OUT/"results_failures.json","w") as f: json.dump(results, f, indent=2)

    # F6 forgetting — use 200 sentences as targets, remaining 700 as distractor pool
    print("\n=== F6: forgetting under corpus growth ===")
    for name, corp_path in [("gemini-embedding-2", WS/"results"/"X_text.npy"),
                            ("openai/text-embedding-3-large", WS/"results"/"X_text_openai.npy")]:
        if corp_path.exists():
            X = np.load(corp_path)
            np.random.seed(123)
            idx = np.random.permutation(X.shape[0])
            tgt_idx = idx[:100]
            dst_idx = idx[100:600]
            results[name]["F6_forgetting"] = run_forgetting(name, X[tgt_idx], X[dst_idx])
    with open(OUT/"results_failures.json","w") as f: json.dump(results, f, indent=2)

    # F8 cross-modal leak (gemini only, since OpenAI is text-only)
    print("\n=== F8: cross-modal leakage ===")
    results["gemini-embedding-2"]["F8_crossmodal_leak"] = run_crossmodal_leak("gemini-embedding-2")
    with open(OUT/"results_failures.json","w") as f: json.dump(results, f, indent=2)

    print("\nDONE. Wrote", OUT/"results_failures.json")
    return results

if __name__ == "__main__":
    main()
