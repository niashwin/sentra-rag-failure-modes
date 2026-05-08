"""Build a diverse corpus of sentences spanning many topics.
This mirrors the paper's approach: natural-language sentences where
'variance concentration' should reflect the model's semantic geometry.
"""
import os, random, json, itertools
from pathlib import Path
WS = Path(os.environ.get("REPO_ROOT", "."))

random.seed(0)

# Seed topics and sentence templates spanning diverse domains.
# We generate ~500 varied sentences.
topics = {
    "biology": [
        "Mitochondria produce ATP through oxidative phosphorylation.",
        "DNA replication occurs during the S phase of the cell cycle.",
        "Photosynthesis converts light energy into chemical energy in plants.",
        "Enzymes are biological catalysts that lower activation energy.",
        "Neurons communicate via synaptic transmission of neurotransmitters.",
        "CRISPR-Cas9 allows targeted editing of genomic DNA sequences.",
        "Ribosomes translate mRNA into polypeptide chains during protein synthesis.",
        "The human genome contains approximately three billion base pairs.",
        "Natural selection drives evolutionary change across populations over time.",
        "Stem cells can differentiate into many specialized cell types.",
    ],
    "physics": [
        "General relativity describes gravity as the curvature of spacetime.",
        "Quantum entanglement links particles across arbitrary distances instantaneously.",
        "The speed of light in vacuum is approximately 299,792 kilometers per second.",
        "Black holes form when massive stars collapse under their own gravity.",
        "Superconductors exhibit zero electrical resistance below a critical temperature.",
        "The Higgs boson was discovered at CERN in 2012.",
        "Dark matter is believed to constitute most of the universe's mass.",
        "Thermodynamic entropy tends to increase in isolated systems.",
        "Photons are the quanta of the electromagnetic field.",
        "Neutrinos oscillate between flavors as they propagate through space.",
    ],
    "history": [
        "The Roman Empire fell in 476 CE after centuries of decline.",
        "The French Revolution began in 1789 with the storming of the Bastille.",
        "World War II ended in 1945 with the surrender of Japan.",
        "The Silk Road connected East Asia to the Mediterranean world.",
        "Ancient Egypt built monumental pyramids along the Nile River.",
        "The Industrial Revolution transformed manufacturing in 18th-century Britain.",
        "Genghis Khan founded the largest contiguous land empire in history.",
        "The Renaissance marked a cultural rebirth starting in 14th-century Italy.",
        "The Berlin Wall fell in November 1989, reunifying Germany.",
        "The Ottoman Empire captured Constantinople in 1453.",
    ],
    "cooking": [
        "A good risotto requires constant stirring and gradual addition of stock.",
        "Caramelization occurs when sugar is heated above 340 degrees Fahrenheit.",
        "Sourdough bread uses wild yeast and lactic acid bacteria for fermentation.",
        "Searing meat creates a flavorful crust through the Maillard reaction.",
        "Emulsions like mayonnaise combine oil and water with an emulsifier.",
        "Pasta should be cooked in heavily salted boiling water.",
        "Knife skills determine the speed and consistency of professional kitchens.",
        "Tempering chocolate produces a glossy finish and satisfying snap.",
        "Dry aging beef concentrates flavor through controlled moisture loss.",
        "Sushi rice is seasoned with vinegar, sugar, and salt.",
    ],
    "sports": [
        "The Tour de France is a three-week cycling race held annually in July.",
        "Soccer's offside rule prevents attackers from waiting behind the defense.",
        "A tennis grand slam consists of four major tournaments each year.",
        "Marathon runners cover 42.195 kilometers on paved roads.",
        "The NBA playoffs feature a bracket of sixteen qualifying teams.",
        "Cricket matches can last up to five days in the test format.",
        "Swimming strokes include freestyle, backstroke, breaststroke, and butterfly.",
        "Olympic weightlifting features the snatch and the clean and jerk.",
        "Formula One cars reach speeds over 370 kilometers per hour.",
        "Chess grandmasters analyze positions many moves ahead.",
    ],
    "music": [
        "A symphony orchestra typically has strings, brass, woodwinds, and percussion.",
        "The circle of fifths organizes musical keys by harmonic relationships.",
        "Jazz improvisation builds on underlying chord progressions.",
        "Bach's fugues employ intricate counterpoint between independent voices.",
        "Electronic dance music often uses a four-on-the-floor kick pattern.",
        "The blues scale includes flattened third, fifth, and seventh notes.",
        "Opera combines vocal performance, orchestral music, and theatrical drama.",
        "Hip-hop emerged in the Bronx during the 1970s.",
        "A guitar amplifier shapes tone through preamp gain and speaker response.",
        "Polyrhythms layer conflicting rhythmic patterns to create complex textures.",
    ],
    "programming": [
        "Rust enforces memory safety through its ownership and borrow checker.",
        "Python uses indentation to delimit blocks of code.",
        "Garbage collection automatically reclaims unreachable memory objects.",
        "A binary search runs in logarithmic time on sorted arrays.",
        "REST APIs use HTTP verbs to manipulate resource representations.",
        "Container images bundle applications with their runtime dependencies.",
        "SQL joins combine rows from multiple tables based on related columns.",
        "Functional programming emphasizes immutability and pure functions.",
        "A hash table provides average constant-time lookup for key-value pairs.",
        "Unit tests verify individual components behave as expected in isolation.",
    ],
    "geography": [
        "The Amazon rainforest spans nine South American countries.",
        "Mount Everest rises to 8,849 meters above sea level.",
        "The Sahara is the largest hot desert on Earth.",
        "Iceland sits on the Mid-Atlantic Ridge and is highly volcanic.",
        "The Great Barrier Reef lies off the coast of northeastern Australia.",
        "The Nile is traditionally considered the longest river in the world.",
        "Tokyo is the most populous metropolitan area globally.",
        "The Andes form the longest continental mountain range on Earth.",
        "Lake Baikal in Siberia is the world's deepest freshwater lake.",
        "Antarctica holds about 70 percent of the planet's fresh water.",
    ],
    "finance": [
        "The Federal Reserve sets monetary policy through the federal funds rate.",
        "Compound interest grows investments exponentially over long time horizons.",
        "Diversification across asset classes reduces portfolio risk.",
        "A stock's price-to-earnings ratio reflects market expectations for growth.",
        "Bond prices move inversely to changes in prevailing interest rates.",
        "Inflation erodes the purchasing power of cash holdings over time.",
        "Hedge funds often use leverage and short selling for active strategies.",
        "Index funds passively track broad market benchmarks at low cost.",
        "Mergers and acquisitions reshape corporate ownership structures.",
        "Venture capital funds back early-stage companies in exchange for equity.",
    ],
    "literature": [
        "Hemingway favored short declarative sentences and understated prose.",
        "Shakespeare wrote 37 plays spanning comedy, tragedy, and history.",
        "Homer's Iliad recounts the final weeks of the Trojan War.",
        "Magical realism blends fantastical elements with realistic settings.",
        "Jane Austen's novels explore class and marriage in Regency England.",
        "Dostoevsky examined moral philosophy through psychological realism.",
        "Haiku poetry follows a five-seven-five syllable pattern in translation.",
        "Modernist authors experimented with stream-of-consciousness narration.",
        "Dante's Divine Comedy describes a journey through hell, purgatory, and paradise.",
        "Toni Morrison's Beloved confronts the legacy of American slavery.",
    ],
    "medicine": [
        "Antibiotics target bacterial cells while sparing human cells.",
        "Vaccines train the immune system using weakened or inactive pathogens.",
        "MRI uses magnetic fields and radio waves to image soft tissue.",
        "Statins lower LDL cholesterol by inhibiting HMG-CoA reductase.",
        "Diabetes mellitus results from impaired insulin production or action.",
        "Chemotherapy targets rapidly dividing cells, including tumor cells.",
        "Blood pressure is measured as systolic over diastolic in millimeters of mercury.",
        "Anesthesia allows painless surgery through reversible loss of sensation.",
        "The placebo effect produces measurable improvements from inert treatments.",
        "Organ transplantation requires immunosuppression to prevent rejection.",
    ],
    "art": [
        "The Mona Lisa hangs in the Louvre Museum in Paris.",
        "Impressionist painters captured transient effects of natural light.",
        "Cubism fragmented subjects into overlapping geometric planes.",
        "Renaissance artists rediscovered perspective and human anatomy.",
        "Oil paint allows slow blending and rich layering on canvas.",
        "Japanese ukiyo-e woodblock prints influenced 19th-century European painters.",
        "Michelangelo sculpted David from a single block of Carrara marble.",
        "Abstract expressionism emerged in New York after the Second World War.",
        "Photography became accepted as fine art in the 20th century.",
        "Street art transforms urban walls into public political commentary.",
    ],
    "weather": [
        "Hurricanes form over warm tropical ocean waters.",
        "Tornadoes are most common in the central United States during spring.",
        "El Niño events warm the eastern equatorial Pacific Ocean.",
        "Monsoons deliver seasonal rainfall to South Asia each summer.",
        "Snowflakes form when supercooled water vapor deposits onto ice nuclei.",
        "Climate change is intensifying extreme weather events globally.",
        "The jet stream steers mid-latitude weather systems from west to east.",
        "Lightning heats air to roughly 30,000 kelvins in microseconds.",
        "Droughts can persist for years under stubborn high-pressure ridges.",
        "Fog forms when humid air cools to its dew point near the surface.",
    ],
    "animals": [
        "Octopuses solve puzzles and unscrew jars using their arms.",
        "Emperor penguins incubate eggs through the Antarctic winter.",
        "Honeybees communicate flower locations through the waggle dance.",
        "Elephants recognize themselves in mirrors and mourn their dead.",
        "Monarch butterflies migrate thousands of kilometers to Mexico each year.",
        "Crows craft and use tools to extract food from difficult places.",
        "Cheetahs accelerate from zero to 100 kilometers per hour in seconds.",
        "Bats use echolocation to navigate and hunt insects in darkness.",
        "Dolphins coordinate hunting strategies through complex vocalizations.",
        "Platypuses are venomous egg-laying mammals native to Australia.",
    ],
    "philosophy": [
        "Kant argued that moral duty arises from pure practical reason.",
        "Plato's cave allegory distinguishes appearance from underlying reality.",
        "Utilitarianism evaluates actions by their contribution to overall happiness.",
        "Descartes established certainty by doubting everything except his own thinking.",
        "Existentialism emphasizes individual freedom and responsibility for meaning.",
        "Hume questioned whether causation could be directly observed.",
        "Confucian ethics center on familial piety and social harmony.",
        "Stoics cultivated equanimity by accepting what lies outside their control.",
        "Wittgenstein argued that the limits of language mark the limits of thought.",
        "Nietzsche proclaimed the death of God and the revaluation of values.",
    ],
}

sentences = list(itertools.chain.from_iterable(topics.values()))
print(f"Seed sentences: {len(sentences)}")

# Expand with paraphrases/variations to get ~500 sentences
# (real production embeddings need enough data for stable PCA/participation ratio)
expansions = []
adjectives = ["remarkable", "surprising", "classic", "fundamental", "well-known",
              "fascinating", "subtle", "crucial", "counterintuitive", "elegant"]
prefixes = ["It is known that ", "Researchers note that ", "In practice, ",
            "Students often learn that ", "A common observation is that ",
            "Interestingly, ", "Historically, ", "Empirically, ",
            "One notable fact: ", "By convention, "]

for s in sentences:
    for p in prefixes[:3]:
        expansions.append(p + s[0].lower() + s[1:])
    for a in adjectives[:2]:
        expansions.append(f"A {a} fact is that {s[0].lower()}{s[1:]}")

all_sentences = sentences + expansions
# Dedupe while preserving order
seen = set()
dedup = []
for s in all_sentences:
    if s not in seen:
        seen.add(s)
        dedup.append(s)

print(f"Total sentences: {len(dedup)}")

# Also create DRM-style lists for false-recall test
# Classic Roediger–McDermott lists
drm_lists = {
    "sleep": ["bed", "rest", "awake", "tired", "dream", "wake", "snooze",
              "blanket", "doze", "slumber", "snore", "nap", "peace", "yawn", "drowsy"],
    "cold":  ["hot", "snow", "warm", "winter", "ice", "wet", "frigid",
              "chilly", "heat", "weather", "freeze", "air", "shiver", "arctic", "frost"],
    "sweet": ["sour", "candy", "sugar", "bitter", "good", "taste", "tooth",
              "nice", "honey", "soda", "chocolate", "heart", "cake", "tart", "pie"],
    "doctor": ["nurse", "sick", "lawyer", "medicine", "health", "hospital", "dentist",
               "physician", "ill", "patient", "office", "stethoscope", "surgeon", "clinic", "cure"],
    "music": ["note", "sound", "piano", "sing", "radio", "band", "melody",
              "horn", "concert", "instrument", "symphony", "jazz", "orchestra", "art", "rhythm"],
}
# Critical lures (not in list but strongly associated): the dict key itself

(WS / "data").mkdir(parents=True, exist_ok=True)
with open(WS / "data" / "corpus.json", "w") as f:
    json.dump({"corpus": dedup, "drm_lists": drm_lists}, f, indent=2)

print(f"Saved corpus: {len(dedup)} sentences + {len(drm_lists)} DRM lists")
