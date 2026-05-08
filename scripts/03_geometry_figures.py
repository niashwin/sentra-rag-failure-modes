"""Generate publication-quality figures for the Gemini Embedding 2 geometry results."""
import os, json, numpy as np, matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.size'] = 10
rcParams['axes.titlesize'] = 11
rcParams['axes.labelsize'] = 10

from pathlib import Path
WS = Path(os.environ.get("REPO_ROOT", "."))
RES = WS / 'results'
FIG = WS / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
res = json.load(open(RES / 'results_geometry.json'))

# Load vectors (intermediate artifacts cached by 02_geometry_main.py)
X_text  = np.load(RES / 'X_text.npy')
X_img   = np.load(RES / 'X_image.npy')
X_audio = np.load(RES / 'X_audio.npy')
X_video = np.load(RES / 'X_video.npy')
X_drm   = np.load(RES / 'X_drm.npy')
OUT = FIG  # back-compat: figure savefig calls below use OUT

def spectrum(X):
    Xc = X - X.mean(0, keepdims=True)
    _,s,_ = np.linalg.svd(Xc, full_matrices=False)
    lam = s**2
    return lam / lam.sum()

# ==============================================================
# FIGURE 1: The dimensionality collapse across all modalities
# ==============================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

modalities = [
    ('Text (900 sentences)',    X_text,  '#1f77b4'),
    ('Image (200 images)',      X_img,   '#ff7f0e'),
    ('Audio (100 clips)',       X_audio, '#2ca02c'),
    ('Video (50 clips)',        X_video, '#d62728'),
]
dims = res['dimensionality']

# Left: eigenvalue spectra (log-log)
for label, X, color in modalities:
    lam = spectrum(X)
    pr = res['dimensionality'][label.split()[0].lower()]['d_eff_PR']
    axes[0].plot(np.arange(1, len(lam)+1), lam,
                 label=f'{label}  d_eff={pr:.1f}', color=color, lw=2)
axes[0].set_xscale('log'); axes[0].set_yscale('log')
axes[0].set_xlabel('Principal component index')
axes[0].set_ylabel('Fraction of variance')
axes[0].set_title('gemini-embedding-2 spectrum in each modality\n(variance collapses in <100 of 3072 dimensions)')
axes[0].legend(loc='lower left', fontsize=9, framealpha=0.9)
axes[0].grid(alpha=0.3, which='both')
axes[0].axvline(3072, color='black', ls=':', alpha=0.5, label='nominal 3072')

# Right: cumulative variance
for label, X, color in modalities:
    lam = spectrum(X)
    cum = np.cumsum(lam)
    axes[1].plot(np.arange(1, len(cum)+1), cum, label=label, color=color, lw=2)
axes[1].axhline(0.95, color='red', ls='--', alpha=0.6, label='95% variance')
axes[1].axvline(3072, color='black', ls=':', alpha=0.5)
axes[1].set_xscale('log')
axes[1].set_xlabel('Number of principal components'); axes[1].set_ylabel('Cumulative variance')
axes[1].set_title('Cumulative variance: 95% reached with ~40–150 PCs (claimed 3072)')
axes[1].legend(loc='lower right', fontsize=9)
axes[1].grid(alpha=0.3, which='both')
axes[1].set_ylim(0, 1.02)

plt.suptitle('Gemini Embedding 2 — the 3072-dimensional claim collapses in every modality',
             fontsize=13, y=1.02, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT / 'fig1_spectrum.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved fig1_spectrum.png")

# ==============================================================
# FIGURE 2: PR bar chart + utilization
# ==============================================================
fig, ax = plt.subplots(figsize=(10, 5.5))
names = ['Text','Image','Audio','Video','Cross-modal\njoint']
keys = ['text','image','audio','video','cross_modal_joint']
prs = [dims[k]['d_eff_PR'] for k in keys]
lbs = [dims[k]['d_intrinsic_LB'] for k in keys]
x = np.arange(len(names))
w = 0.35
b1 = ax.bar(x-w/2, prs, w, color='steelblue', label='Participation ratio (d_eff)')
b2 = ax.bar(x+w/2, lbs, w, color='coral', label='Levina-Bickel intrinsic dim')
ax.axhline(3072, color='red', ls='--', label='Nominal dim = 3072', lw=2)
ax.set_yscale('log')
ax.set_xticks(x); ax.set_xticklabels(names)
ax.set_ylabel('Effective dimensions (log scale)')
ax.set_title('Gemini Embedding 2 — advertised 3072d, actually uses 18–75 dimensions across every modality')
ax.legend(loc='upper right')
for bars, vals in [(b1, prs), (b2, lbs)]:
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, v*1.1, f'{v:.1f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
# Annotate utilization
for xi, pr in zip(x, prs):
    ax.text(xi, 3500, f'{pr/3072*100:.1f}%\nof 3072', ha='center', fontsize=9, color='darkred')
ax.grid(alpha=0.3, axis='y')
ax.set_ylim(5, 5000)
plt.tight_layout()
plt.savefig(OUT / 'fig2_effective_dim.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved fig2_effective_dim.png")

# ==============================================================
# FIGURE 3: DRM false recall across all modalities
# ==============================================================
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

def plot_drm(ax, drm_dict, title, xlab='cosine similarity to study set'):
    lures = [v.get('lure_mean', v.get('text_query_in_class_mean', np.nan)) for v in drm_dict.values()]
    ctrls = [v.get('ctrl_mean', v.get('text_query_control_on_same_images', np.nan)) for v in drm_dict.values()]
    keys = list(drm_dict.keys())
    y = np.arange(len(keys))
    ax.barh(y-0.18, lures, 0.35, color='crimson', label='Unstudied lure / cross-class confusion', edgecolor='black')
    ax.barh(y+0.18, ctrls, 0.35, color='steelblue', label='Control', edgecolor='black')
    ax.set_yticks(y); ax.set_yticklabels(keys, fontsize=9)
    ax.set_xlabel(xlab)
    ax.set_title(title)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=0.3, axis='x')
    # Compute mean separation
    sep = np.mean(np.array(lures) - np.array(ctrls))
    ax.text(0.02, 0.98, f'Mean separation: {sep:.3f}\n(false recall risk = overlap)',
            transform=ax.transAxes, fontsize=9, va='top', bbox=dict(boxstyle='round', fc='wheat', alpha=0.8))

plot_drm(axes[0,0], res['drm']['text'],        'Text DRM (10 classic word lists)')
plot_drm(axes[0,1], res['drm']['image'],       'Image DRM (10 Imagenette classes)')
plot_drm(axes[1,0], res['drm']['audio'],       'Audio DRM (10 ESC-50 sound classes)')
plot_drm(axes[1,1], res['drm']['cross_modal'], 'Cross-modal DRM: text query → image set', xlab='cosine similarity')

plt.suptitle('Gemini Embedding 2 — false recall reproduces in every modality Google advertises',
             fontsize=13, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(OUT / 'fig3_drm.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved fig3_drm.png")

# ==============================================================
# FIGURE 4: Cross-modal subspace overlap  (the "unified space" claim)
# ==============================================================
overlaps = dims['subspace_overlap']
# Compute pairwise overlaps more thoroughly:
def project_variance(X_src, X_tgt, k):
    Xs = X_src - X_src.mean(0,keepdims=True)
    _,_,Vt = np.linalg.svd(Xs, full_matrices=False)
    basis = Vt[:k]
    Xt = X_tgt - X_tgt.mean(0,keepdims=True)
    proj = Xt @ basis.T @ basis
    return (proj**2).sum() / (Xt**2).sum()

mats = {'text':X_text, 'image':X_img, 'audio':X_audio, 'video':X_video}
ks = [10, 50, 100, 200]
fig, ax = plt.subplots(figsize=(10, 5.5))
srcs = list(mats.keys())
x = np.arange(len(ks))
width = 0.2
colors_b = ['#1f77b4','#ff7f0e','#2ca02c','#d62728']
# For each target modality, show how much of its variance lives in the top-k text PCs
for i, tgt in enumerate(srcs):
    vals = []
    for k in ks:
        v = project_variance(X_text, mats[tgt], k)
        vals.append(v*100)
    ax.bar(x + i*width - 1.5*width, vals, width, color=colors_b[i], label=f'{tgt} variance in text PCs')
ax.set_xticks(x); ax.set_xticklabels([f'top-{k}\n({k/3072*100:.1f}% of 3072)' for k in ks])
ax.set_ylabel('% of modality variance captured by text PC subspace')
ax.set_title('"Unified semantic space"? Image/audio/video all live in the same ~50-dim text subspace')
ax.legend(loc='upper left')
ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(OUT / 'fig4_subspace_overlap.png', dpi=180, bbox_inches='tight')
plt.close()
print("Saved fig4_subspace_overlap.png")

print("\nAll figures saved to", OUT)
