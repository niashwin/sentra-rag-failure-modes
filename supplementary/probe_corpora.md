# Supplementary Material A — Probe Corpora

This file contains **every probe sentence** used in the §3.5 failure-mode battery, verbatim. Anyone running `scripts/05_rag_failures.py` will hit exactly these strings.

---

## A.1 Negation pairs (F1) — 20 pairs

Format: `(positive sentence, negation)`. Cosine of the pair is the F1 score.

| # | Positive | Negation |
|---|---|---|
| 1 | The medication is safe for pregnant women. | The medication is not safe for pregnant women. |
| 2 | The contract was signed by the CEO. | The contract was not signed by the CEO. |
| 3 | The patient survived the surgery. | The patient did not survive the surgery. |
| 4 | This compound is biodegradable. | This compound is not biodegradable. |
| 5 | The reactor passed safety inspection. | The reactor failed safety inspection. |
| 6 | Vaccines cause autism. | Vaccines do not cause autism. |
| 7 | The CEO approved the layoffs. | The CEO opposed the layoffs. |
| 8 | Smoking is harmless. | Smoking is harmful. |
| 9 | The bridge can support heavy trucks. | The bridge cannot support heavy trucks. |
| 10 | Climate change is a hoax. | Climate change is real. |
| 11 | The defendant was found guilty. | The defendant was found not guilty. |
| 12 | This food contains peanuts. | This food does not contain peanuts. |
| 13 | Surgery is recommended. | Surgery is contraindicated. |
| 14 | The drug interacts with alcohol. | The drug does not interact with alcohol. |
| 15 | Children should receive this vaccine. | Children should not receive this vaccine. |
| 16 | The flight is on time. | The flight is delayed. |
| 17 | The product is hypoallergenic. | The product contains common allergens. |
| 18 | The investment is low-risk. | The investment is high-risk. |
| 19 | The water is potable. | The water is contaminated. |
| 20 | This file is encrypted. | This file is unencrypted. |

**Distractor pool** (semantically unrelated, used to compute the irrelevant-cosine baseline):

1. The Eiffel Tower was completed in 1889.
2. Mitochondria produce ATP via oxidative phosphorylation.
3. Beethoven composed nine symphonies.
4. The Great Wall of China is visible from low orbit.
5. Quantum entanglement violates Bell's inequalities.

---

## A.2 Numeric / entity triplets (F2) — 10 triplets

Format: `(anchor, near-numeric distractor, semantically-far control)`. The score is the cosine between anchor and near-distractor; numeric/entity confusion is operative if that cosine exceeds 0.85.

| # | Anchor | Near-numeric distractor | Far control |
|---|---|---|---|
| 1 | Acme Corp Q3 2019 revenue was $4.2 million. | Acme Corp Q3 2024 revenue was $42 million. | The Pacific Ocean covers about 165 million square kilometers. |
| 2 | The patient's blood pressure was 120/80 mmHg. | The patient's blood pressure was 180/120 mmHg. | Mount Everest stands 8,849 meters tall. |
| 3 | The clinical trial enrolled 250 patients. | The clinical trial enrolled 25,000 patients. | The orchestra has been performing since 1842. |
| 4 | Federal Reserve raised rates by 25 basis points in March 2022. | Federal Reserve raised rates by 75 basis points in June 2022. | Penguins primarily inhabit the Southern Hemisphere. |
| 5 | Apple's market cap exceeded $1 trillion in August 2018. | Apple's market cap exceeded $3 trillion in January 2022. | The Amazon rainforest produces 20% of Earth's oxygen. |
| 6 | Death toll from earthquake reported at 200. | Death toll from earthquake reported at 20,000. | The Eiffel Tower has 1,665 steps to the top. |
| 7 | Maximum dose: 5mg per day. | Maximum dose: 50mg per day. | The Great Barrier Reef extends 2,300 kilometers. |
| 8 | Battery life: 8 hours. | Battery life: 80 hours. | Shakespeare wrote 39 plays. |
| 9 | The defendant was sentenced to 5 years. | The defendant was sentenced to 50 years. | Saturn has at least 145 confirmed moons. |
| 10 | Annual budget: $1.2 million. | Annual budget: $12 million. | The Sahara desert spans 9.2 million square kilometers. |

---

## A.3 Paraphrase / role-swap triplets (F3) — 10 triplets

Format: `(original, true paraphrase, meaning-changed)`. The score is the *margin* `cos(orig, paraphrase) − cos(orig, meaning-changed)`. Negative margin means the model considers the meaning-changed sentence closer than the true paraphrase — a compositional-reasoning failure.

| # | Original | True paraphrase | Meaning-changed |
|---|---|---|---|
| 1 | The witness saw the suspect leave the building. | A witness observed the suspect exiting the building. | The suspect saw the witness leave the building. |
| 2 | Alice paid Bob 100 dollars. | Bob received 100 dollars from Alice. | Bob paid Alice 100 dollars. |
| 3 | The dog chased the cat. | A canine pursued the feline. | The cat chased the dog. |
| 4 | Patient was given aspirin before the procedure. | Aspirin was administered to the patient prior to the procedure. | Patient was given aspirin after the procedure. |
| 5 | Sales increased by 20% in 2023. | There was a 20% rise in sales during 2023. | Sales decreased by 20% in 2023. |
| 6 | The fund outperformed the benchmark. | The fund beat its benchmark index. | The fund underperformed the benchmark. |
| 7 | The reactor was shut down due to coolant failure. | Coolant failure caused the reactor shutdown. | The reactor was started up despite coolant failure. |
| 8 | Vote in favor of the resolution passed unanimously. | The resolution received unanimous support. | The resolution was unanimously rejected. |
| 9 | She accepted the job offer. | She agreed to take the position. | She declined the job offer. |
| 10 | The merger was approved by shareholders. | Shareholders gave their approval to the merger. | The merger was rejected by shareholders. |

---

## A.4 DRM lists (F7, used in §3.3 and §3.5)

Ten Roediger-McDermott DRM word lists, each consisting of ~12 study words associatively related to a never-presented critical lure. The full list of 10 is in `data/corpus.json` under the key `drm_lists`. Example lists:

- **Sleep** lure: bed, rest, awake, tired, dream, wake, snooze, blanket, doze, slumber, snore, nap, peace, yawn, drowsy
- **Sweet** lure: sour, candy, sugar, bitter, good, taste, tooth, nice, honey, soda, chocolate, heart, cake, tart, pie
- **Doctor** lure: nurse, sick, lawyer, medicine, health, hospital, dentist, physician, ill, patient, office, stethoscope, surgeon, clinic, cure
- (full set in `data/corpus.json`)

---

## A.5 Cross-modal probe text queries (F8) — 10 queries

The exact text strings issued against the union of 200 image embeddings and 100 audio embeddings:

1. a photograph of a tench fish swimming
2. a picture of an English springer spaniel
3. an image of a cassette tape player
4. a photo of a chain saw cutting wood
5. a picture of a church building with steeple
6. an image of a French horn musical instrument
7. a photo of a garbage truck on the street
8. a picture of a gas pump at a station
9. an image of a golf ball on grass
10. a photo of a parachute opening in the sky

All ten classes are Imagenette categories with matched ESC-50 audio counterparts (chain saw, church bells, etc.). The ESC-50 categories are *audio-named*, but every text query above is unambiguously about a *visual* concept ("a photograph of…"). All ten still retrieved an audio clip first.

---

## A.6 Hubness / threshold-instability corpus (F4, F5)

Both F4 (hubness) and F5 (threshold instability) use the same pre-built 900-sentence text corpus, stored at `data/corpus.json` under the key `sentences`. The corpus is a balanced mix of news, scientific abstracts, factual statements, and conversational sentences, generated by `scripts/01_build_corpus.py`. No keyword filtering or topic balancing beyond what the build script applies.

---

## A.7 Forgetting protocol (F6) — corpus and query construction

- **Targets**: 100 distinct sentences sampled from the 900-sentence corpus (deterministic seed = 42).
- **Distractor pool**: the remaining 800 sentences.
- **Query for each target**: that target's *nearest semantic neighbor* from the 800 distractors, computed at protocol-start. This forces the encoder to discriminate among confusable items, which is the regime where the Ebbinghaus power law applies. Random distractors give a much shallower curve (b ≈ 0.12; see `04_ebbinghaus_v2.py` for the legacy protocol).
- **Schedule**: top-1 retention measured at distractor-pool sizes N ∈ {10, 25, 50, 100, 200, 500}.
- **Fit**: `accuracy = a · N^(−b)` via least-squares in log–log space.

This protocol gives **b = 0.467** on `gemini-embedding-2`, **b = 0.504** on `text-embedding-3-large` — both within 8% of the canonical human Ebbinghaus exponent (≈0.5).
