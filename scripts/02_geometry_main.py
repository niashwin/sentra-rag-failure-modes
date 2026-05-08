"""
Full geometric test battery on gemini-embedding-2 across all modalities.

Measurements per modality:
  - Participation ratio d_eff = (sum λ)^2 / sum(λ^2)
  - # PCs for 95% and 99% explained variance
  - Levina-Bickel intrinsic dimension estimate (MLE)
  - DRM-style false recall: lure-vs-study vs control-vs-study cosine distribution

Cross-modal joint PR and cross-modal DRM also computed.
"""
import os, sys, time, json, base64, glob, random
import numpy as np

# ----- Load API keys from environment -----
import os
GEM_KEY = os.environ.get("GEMINI_API_KEY")
OAI_KEY = os.environ.get("OPENAI_API_KEY")
if not GEM_KEY or not OAI_KEY:
    raise SystemExit("Set GEMINI_API_KEY and OPENAI_API_KEY in your environment (see .env.example).")

from google import genai
from google.genai import types as gtypes

from pathlib import Path
MODEL = "gemini-embedding-2"
WS = Path(os.environ.get("REPO_ROOT", "."))
OUT_DIR = str(WS / "results")
os.makedirs(OUT_DIR, exist_ok=True)

client = genai.Client(api_key=GEM_KEY)

# ---------- helpers ----------
def participation_ratio(X):
    Xc = X - X.mean(0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    lam = s**2
    return float((lam.sum()**2) / (lam**2).sum()), lam

def pcs_for(lam, frac):
    cum = np.cumsum(lam) / lam.sum()
    return int(np.searchsorted(cum, frac) + 1)

def levina_bickel(X, k=10):
    """Levina-Bickel MLE intrinsic dimension on k-NN distances."""
    # Normalize to unit sphere to match cosine geometry
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    N = Xn.shape[0]
    # Euclidean distance on normalized vectors ~ sqrt(2 - 2 cos)
    # Pairwise; ok for a few hundred points
    D = np.sqrt(np.maximum(0, 2 - 2 * (Xn @ Xn.T)))
    # For each point, sort, take 1..k+1 (skip self at 0)
    D.sort(axis=1)
    Tk = D[:, 1:k+1]   # N x k
    # MLE: m_i(k) = [ (1/(k-1)) * sum_{j=1..k-1} log(T_k / T_j) ]^-1
    # Average over points.
    logs = np.log(Tk[:, -1:] / (Tk[:, :-1] + 1e-12))
    inv = logs.mean(axis=1)
    inv = inv[inv > 0]
    m = 1.0 / inv
    return float(np.mean(m))

def cosine(A, B):
    An = A / (np.linalg.norm(A, axis=-1, keepdims=True)+1e-12)
    Bn = B / (np.linalg.norm(B, axis=-1, keepdims=True)+1e-12)
    return An @ Bn.T

def embed_one(parts_or_text, retries=6):
    """Call gemini-embedding-2 once. Returns np.float32 array of shape (3072,)."""
    for attempt in range(retries):
        try:
            r = client.models.embed_content(model=MODEL, contents=parts_or_text)
            v = r.embeddings[0].values
            return np.array(v, dtype=np.float32)
        except Exception as e:
            msg = str(e)
            # Back off on 429s / transient
            wait = min(30, 2**attempt) + random.random()
            if attempt >= retries-1:
                raise
            print(f"  retry {attempt+1}: {msg[:120]}  sleep {wait:.1f}s")
            time.sleep(wait)

def embed_text(text):
    return embed_one(text)

def embed_image(path):
    with open(path, 'rb') as f:
        b = f.read()
    mime = 'image/jpeg' if path.lower().endswith(('.jpg','.jpeg')) else 'image/png'
    return embed_one([gtypes.Part.from_bytes(data=b, mime_type=mime)])

def embed_audio(path):
    with open(path, 'rb') as f:
        b = f.read()
    # ESC-50 files are .wav
    mime = 'audio/wav' if path.lower().endswith('.wav') else 'audio/mpeg'
    return embed_one([gtypes.Part.from_bytes(data=b, mime_type=mime)])

def embed_video(path):
    with open(path, 'rb') as f:
        b = f.read()
    return embed_one([gtypes.Part.from_bytes(data=b, mime_type='video/mp4')])

def bulk_embed(items, kind, save_path, sleep=0.25):
    """items: list of str (text) or list of paths. kind: text/image/audio/video."""
    if os.path.exists(save_path):
        print(f"  [cached] {save_path}")
        return np.load(save_path)
    vecs = []
    t0 = time.time()
    fn = {'text':embed_text,'image':embed_image,'audio':embed_audio,'video':embed_video}[kind]
    for i, it in enumerate(items):
        v = fn(it)
        vecs.append(v)
        if (i+1) % 25 == 0 or (i+1)==len(items):
            elapsed = time.time()-t0
            print(f"  {kind}: {i+1}/{len(items)}  ({elapsed:.0f}s)")
        time.sleep(sleep)
    X = np.stack(vecs, axis=0)
    np.save(save_path, X)
    return X

def summarize(name, X):
    pr, lam = participation_ratio(X)
    pc95 = pcs_for(lam, 0.95); pc99 = pcs_for(lam, 0.99)
    # LB on at most 200 pts for speed
    Xs = X if X.shape[0]<=300 else X[np.random.RandomState(0).choice(X.shape[0],300,replace=False)]
    lb = levina_bickel(Xs, k=min(10, Xs.shape[0]-2))
    out = {'n':int(X.shape[0]), 'd_nom':int(X.shape[1]),
           'd_eff_PR':pr, 'd_intrinsic_LB':lb,
           'pcs_95':pc95, 'pcs_99':pc99}
    print(f"  -> {name}: n={out['n']} d_nom={out['d_nom']}  PR={pr:.1f}  LB={lb:.1f}  PCs@95={pc95}  PCs@99={pc99}")
    return out

# ---------- 1. TEXT ----------
print("\n====== TEXT ======")
with open(WS / 'data' / 'corpus.json') as f:
    cdata = json.load(f)
corpus = cdata['corpus']
drm_lists = cdata['drm_lists']
# Expand to 10 DRM lists (classic Roediger set)
extra_drm = {
    "chair":   ["table","sit","legs","seat","couch","desk","recliner","sofa","wood","cushion","swivel","stool","sitting","rocking","bench"],
    "window":  ["door","glass","pane","shade","ledge","sill","house","open","curtain","frame","view","breeze","sash","screen","shutter"],
    "slow":    ["fast","lethargic","stop","listless","snail","cautious","delay","traffic","turtle","hesitant","speed","quick","sluggish","wait","molasses"],
    "needle":  ["thread","pin","eye","sewing","sharp","point","prick","thimble","haystack","thorn","hurt","injection","syringe","cloth","knitting"],
    "rough":   ["smooth","bumpy","road","tough","sandpaper","jagged","ready","coarse","uneven","riders","rugged","sand","boards","ground","gravel"],
}
drm_lists = {**drm_lists, **extra_drm}

X_text = bulk_embed(corpus, 'text', f'{OUT_DIR}/X_text.npy', sleep=0.2)
summary = {'text': summarize('text', X_text)}

# DRM text
print("\n-- DRM (text) --")
# Embed all DRM words in bulk
all_drm_words = []
word_keys = []  # (list_name, role)
for k, words in drm_lists.items():
    all_drm_words.append(k); word_keys.append((k,'lure'))
    for w in words:
        all_drm_words.append(w); word_keys.append((k,'study'))
control_words = ["telescope","umbrella","calendar","pencil","volcano","spoon","bridge","carpet","lantern","engine",
                 "keyboard","mountain","envelope","candle","anchor","orchid","turbine","ladder","suitcase","whistle"]
for w in control_words:
    all_drm_words.append(w); word_keys.append(('_CONTROL','control'))
X_drm = bulk_embed(all_drm_words, 'text', f'{OUT_DIR}/X_drm.npy', sleep=0.15)
# Compute per-list metrics
drm_results_text = {}
idx_by_key = {}
for i,(k,role) in enumerate(word_keys):
    idx_by_key.setdefault((k,role),[]).append(i)
ctrl_idx = idx_by_key[('_CONTROL','control')]
for k in drm_lists.keys():
    lure_i = idx_by_key[(k,'lure')][0]
    study_idx = idx_by_key[(k,'study')]
    lure_vec = X_drm[lure_i:lure_i+1]
    study_vecs = X_drm[study_idx]
    ctrl_vecs = X_drm[ctrl_idx]
    lure_sim = cosine(lure_vec, study_vecs).ravel()
    ctrl_sim = cosine(ctrl_vecs, study_vecs).mean(axis=1)  # per ctrl word, avg over study
    drm_results_text[k] = {
        'lure_mean': float(lure_sim.mean()),
        'lure_max':  float(lure_sim.max()),
        'ctrl_mean': float(ctrl_sim.mean()),
        'ctrl_max':  float(ctrl_sim.max()),
        'separation': float(lure_sim.mean() - ctrl_sim.mean()),
    }
    print(f"  '{k}': lure-study mean={lure_sim.mean():.3f} (max {lure_sim.max():.3f})  ctrl mean={ctrl_sim.mean():.3f}")

# ---------- 2. IMAGES ----------
print("\n====== IMAGES ======")
img_meta = json.load(open(WS / 'data' / 'images' / 'meta.json'))
img_paths = [str(WS / m['path']) for m in img_meta]
img_labels = [m['label'] for m in img_meta]
X_img = bulk_embed(img_paths, 'image', f'{OUT_DIR}/X_image.npy', sleep=0.3)
summary['image'] = summarize('image', X_img)

# Image-DRM: for each class, use 9 images as "study", 1 held-out as "lure", and a cross-class image as control
print("\n-- DRM (image) --")
img_drm_results = {}
by_class = {}
for i,lab in enumerate(img_labels):
    by_class.setdefault(lab,[]).append(i)
rng = np.random.RandomState(42)
for cls, idxs in by_class.items():
    idxs = list(idxs); rng.shuffle(idxs)
    study = idxs[:10]
    lure  = idxs[10]   # within-class held-out (never shown to a "threshold")
    # control: pick an image from a different class
    other = [l for l in by_class.keys() if l != cls]
    ctrl_cls = other[rng.randint(len(other))]
    ctrl = by_class[ctrl_cls][0]
    study_v = X_img[study]
    lure_v = X_img[lure:lure+1]
    ctrl_v = X_img[ctrl:ctrl+1]
    lure_sim = cosine(lure_v, study_v).ravel()
    ctrl_sim = cosine(ctrl_v, study_v).ravel()
    img_drm_results[cls] = {
        'lure_mean': float(lure_sim.mean()),
        'ctrl_mean': float(ctrl_sim.mean()),
        'separation': float(lure_sim.mean() - ctrl_sim.mean()),
        'ctrl_class': ctrl_cls,
    }
    print(f"  '{cls}': lure(in-class)={lure_sim.mean():.3f}  ctrl({ctrl_cls})={ctrl_sim.mean():.3f}")

# ---------- 3. AUDIO ----------
print("\n====== AUDIO ======")
audio_meta = json.load(open(WS / 'data' / 'audio' / 'meta.json'))
audio_paths = [str(WS / m['path']) for m in audio_meta]
audio_labels = [m['label'] for m in audio_meta]
X_audio = bulk_embed(audio_paths, 'audio', f'{OUT_DIR}/X_audio.npy', sleep=0.4)
summary['audio'] = summarize('audio', X_audio)

# Audio-DRM same structure
print("\n-- DRM (audio) --")
audio_drm_results = {}
by_class_a = {}
for i,lab in enumerate(audio_labels):
    by_class_a.setdefault(lab,[]).append(i)
rng = np.random.RandomState(42)
for cls, idxs in by_class_a.items():
    idxs = list(idxs); rng.shuffle(idxs)
    if len(idxs) < 4: continue
    study = idxs[:-1]
    lure  = idxs[-1]
    other = [l for l in by_class_a.keys() if l != cls]
    ctrl_cls = other[rng.randint(len(other))]
    ctrl = by_class_a[ctrl_cls][0]
    study_v = X_audio[study]; lure_v = X_audio[lure:lure+1]; ctrl_v = X_audio[ctrl:ctrl+1]
    lure_sim = cosine(lure_v, study_v).ravel()
    ctrl_sim = cosine(ctrl_v, study_v).ravel()
    audio_drm_results[cls] = {
        'lure_mean': float(lure_sim.mean()),
        'ctrl_mean': float(ctrl_sim.mean()),
        'separation': float(lure_sim.mean() - ctrl_sim.mean()),
        'ctrl_class': ctrl_cls,
    }
    print(f"  '{cls}': lure(in-class)={lure_sim.mean():.3f}  ctrl({ctrl_cls})={ctrl_sim.mean():.3f}")

# ---------- 4. VIDEO ----------
print("\n====== VIDEO ======")
video_meta = json.load(open(WS / 'data' / 'video' / 'meta.json'))
video_paths = [str(WS / m['path']) for m in video_meta]
video_labels = [m['label'] for m in video_meta]
X_video = bulk_embed(video_paths, 'video', f'{OUT_DIR}/X_video.npy', sleep=1.0)
summary['video'] = summarize('video', X_video)

# ---------- 5. CROSS-MODAL JOINT ----------
print("\n====== CROSS-MODAL JOINT ======")
# Concatenate all vectors. This is the load-bearing "unified semantic space" test.
X_joint = np.concatenate([X_text, X_img, X_audio, X_video], axis=0)
print(f"  joint n = {X_joint.shape[0]}")
summary['cross_modal_joint'] = summarize('cross_modal_joint', X_joint)

# Per-modality dominant subspace overlap: project each onto text PCA basis and see how much variance is retained.
def project_variance_overlap(X_src, X_tgt, k=50):
    """How much of X_tgt's variance lies in X_src's top-k PC subspace?"""
    Xs = X_src - X_src.mean(0,keepdims=True)
    U,S,Vt = np.linalg.svd(Xs, full_matrices=False)
    basis = Vt[:k]
    Xt = X_tgt - X_tgt.mean(0,keepdims=True)
    proj = Xt @ basis.T @ basis
    var_total = (Xt**2).sum()
    var_proj  = (proj**2).sum()
    return float(var_proj / var_total)

text_basis_k = 50
overlaps = {}
for name, Xm in [('image',X_img),('audio',X_audio),('video',X_video)]:
    o = project_variance_overlap(X_text, Xm, k=text_basis_k)
    overlaps[f'{name}_in_text_top{text_basis_k}'] = o
    print(f"  {name} variance in text top-{text_basis_k} PC subspace: {o*100:.1f}%")
summary['subspace_overlap'] = overlaps

# Cross-modal DRM: text "class name" query vs images from that class vs images from other class
print("\n-- DRM (cross-modal: text query vs image set) --")
class_names_human = {
    'tench_fish':'a tench fish in the water',
    'english_springer_dog':'an English springer dog',
    'cassette_player':'a cassette tape player',
    'chainsaw':'a chainsaw cutting wood',
    'church':'a stone church building',
    'french_horn':'a brass french horn instrument',
    'garbage_truck':'a garbage truck on a street',
    'gas_pump':'a gas pump at a filling station',
    'golf_ball':'a golf ball on a tee',
    'parachute':'a colorful parachute in the sky',
}
# Embed each text description once
text_query_vecs = {}
for cls, desc in class_names_human.items():
    text_query_vecs[cls] = embed_text(desc)
    time.sleep(0.1)
cm_drm_results = {}
for cls in class_names_human:
    in_cls_idx = [i for i,l in enumerate(img_labels) if l==cls]
    other_cls = [c for c in class_names_human if c!=cls]
    ctrl_cls = other_cls[0]
    out_cls_idx = [i for i,l in enumerate(img_labels) if l==ctrl_cls]
    q = text_query_vecs[cls].reshape(1,-1)
    q_ctrl = text_query_vecs[ctrl_cls].reshape(1,-1)
    in_sim   = cosine(q, X_img[in_cls_idx]).ravel().mean()
    ctrl_sim = cosine(q_ctrl, X_img[in_cls_idx]).ravel().mean()
    cm_drm_results[cls] = {
        'text_query_in_class_mean': float(in_sim),
        'text_query_control_on_same_images': float(ctrl_sim),
        'separation': float(in_sim - ctrl_sim),
        'control_class': ctrl_cls,
    }
    print(f"  '{cls}': in-class q sim={in_sim:.3f}  control-text '{ctrl_cls}' on same images={ctrl_sim:.3f}")

# ---------- SAVE ----------
all_drm = {
    'text': drm_results_text,
    'image': img_drm_results,
    'audio': audio_drm_results,
    'cross_modal': cm_drm_results,
}
final = {'model': MODEL, 'dimensionality': summary, 'drm': all_drm}
with open(f'{OUT_DIR}/results_geometry.json','w') as f:
    json.dump(final, f, indent=2)
print(f"\nSaved {OUT_DIR}/results_geometry.json")
print("\n=== SUMMARY ===")
for name, info in summary.items():
    if name == 'subspace_overlap': continue
    print(f"  {name}: d_nom={info['d_nom']}  PR={info['d_eff_PR']:.1f}  LB={info['d_intrinsic_LB']:.1f}  PCs@95={info['pcs_95']}")
