import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import os
import re

DELTA_FILES = {
    "ft - base": "deltas_ft_vs_base.pt",
    "pt - base": "deltas_pt_vs_base.pt",
    "ft - pt":   "deltas_ft_vs_pt.pt",
}

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = ["#4C72B0", "#DD8452", "#55A868"]


def load_flat(path):
    deltas = torch.load(path, map_location="cpu")
    return torch.cat([v.float().flatten() for v in deltas.values()]).numpy()


def load_per_layer(path):
    deltas = torch.load(path, map_location="cpu")
    return {name: v.float().flatten().numpy() for name, v in deltas.items()}


# ── Figure 1: distributions — three ranges per comparison ────────────────────
# row 0: [0, 0.5]   row 1: (0.5, 50)   row 2: [50, inf)
BINS = [150, 100, 50]
RANGES = [(0, 0.5), (0.5, 50), (50, None)]
RANGE_LABELS = ["0 – 0.5", "0.5 – 50", "50+"]

fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle("|Δ weight| distributions by range", fontsize=13)

for col, (label, fname), color in zip(range(3), DELTA_FILES.items(), COLORS):
    vals = np.abs(load_flat(os.path.join(HERE, fname)))

    for row, (lo, hi), rlabel, bins in zip(range(3), RANGES, RANGE_LABELS, BINS):
        if hi is None:
            band = vals[vals >= lo]
        else:
            band = vals[(vals >= lo) & (vals < hi)]

        ax = axes[row, col]
        ax.set_xlabel("|Δ weight|")
        ax.set_ylabel("Density")
        if col == 0:
            ax.set_ylabel(f"{rlabel}\nDensity")
        if row == 0:
            ax.set_title(label)

        if len(band) > 0:
            ax.hist(band, bins=bins, color=color, alpha=0.8, density=True)
            ax.text(0.97, 0.97, f"n={len(band):,}\nμ={band.mean():.4f}\nmax={band.max():.4f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8,
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))
        else:
            ax.text(0.5, 0.5, "no values", transform=ax.transAxes,
                    ha="center", va="center", fontsize=10, color="gray")

plt.tight_layout()
out1 = os.path.join(HERE, "plot_overall_distributions.png")
plt.savefig(out1, dpi=150)
print(f"Saved: {out1}")
plt.close()


# ── Figure 2: per-layer L2 norm heatmap ───────────────────────────────────────
layer_norms = {}
for label, fname in DELTA_FILES.items():
    deltas = torch.load(os.path.join(HERE, fname), map_location="cpu")
    layer_norms[label] = {
        name: v.float().norm().item() for name, v in deltas.items()
    }

param_names = list(layer_norms[list(layer_norms.keys())[0]].keys())
matrix = np.array([[layer_norms[label][n] for n in param_names]
                   for label in DELTA_FILES])

VMIN = matrix.min()
VMAX = matrix.max()

n_params = len(param_names)
fig, ax = plt.subplots(figsize=(max(24, n_params * 0.18), 5))
im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=VMIN, vmax=VMAX)
ax.set_yticks(range(len(DELTA_FILES)))
ax.set_yticklabels(list(DELTA_FILES.keys()))
ax.set_xticks(range(n_params))
ax.set_xticklabels(param_names, rotation=90, fontsize=5)
ax.set_title("Per-parameter L2 norm of weight deltas")
plt.colorbar(im, ax=ax, label="L2 norm")
plt.tight_layout()
out2 = os.path.join(HERE, "plot_perlayer_l2norm.png")
plt.savefig(out2, dpi=150, bbox_inches="tight")
print(f"Saved: {out2}")
plt.close()


# ── Figure 2b: per-transformer-block L2 norm heatmaps ────────────────────────
layer_pattern = re.compile(r'model\.layers\.(\d+)\.(.*)')
layer_groups = {}
for name in param_names:
    m = layer_pattern.match(name)
    if m:
        idx = int(m.group(1))
        layer_groups.setdefault(idx, []).append(name)

n_layers = max(layer_groups.keys()) + 1
# VMIN/VMAX already computed above — same scale as plot 2
ncols = 7
nrows = (n_layers + ncols - 1) // ncols

fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 2.5))
fig.suptitle("Per-transformer-block L2 norm of weight deltas", fontsize=13)

for layer_idx in range(n_layers):
    row, col = divmod(layer_idx, ncols)
    ax = axes[row, col]
    names = layer_groups[layer_idx]
    short = [n.replace(f"model.layers.{layer_idx}.", "") for n in names]
    sub = np.array([[layer_norms[label][n] for n in names] for label in DELTA_FILES])
    im = ax.imshow(sub, aspect="auto", cmap="viridis", vmin=VMIN, vmax=VMAX)
    ax.set_title(f"Layer {layer_idx}", fontsize=8)
    ax.set_yticks(range(len(DELTA_FILES)))
    ax.set_yticklabels(list(DELTA_FILES.keys()) if col == 0 else [], fontsize=6)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short, rotation=90, fontsize=6)

for idx in range(n_layers, nrows * ncols):
    axes[divmod(idx, ncols)].set_visible(False)

plt.tight_layout(rect=[0, 0, 0.95, 1])
cbar_ax = fig.add_axes([0.96, 0.05, 0.012, 0.88])
fig.colorbar(im, cax=cbar_ax, label="L2 norm")
out2b = os.path.join(HERE, "plot_perlayer_l2norm_by_block.png")
plt.savefig(out2b, dpi=150, bbox_inches="tight")
print(f"Saved: {out2b}")
plt.close()


# ── Figure 2c: per-transformer-block L2 norm — ft - base only, own scale ─────
ft_norms = layer_norms["ft - base"]
ft_matrix_vals = [ft_norms[n] for layer_idx in range(n_layers) for n in layer_groups[layer_idx]]
FT_VMIN = min(ft_matrix_vals)
FT_VMAX = max(ft_matrix_vals)

fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 2.5))
fig.suptitle("Per-transformer-block L2 norm — ft - base (own scale)", fontsize=13)

for layer_idx in range(n_layers):
    row, col = divmod(layer_idx, ncols)
    ax = axes[row, col]
    names = layer_groups[layer_idx]
    short = [n.replace(f"model.layers.{layer_idx}.", "") for n in names]
    sub = np.array([[ft_norms[n] for n in names]])
    im = ax.imshow(sub, aspect="auto", cmap="viridis", vmin=FT_VMIN, vmax=FT_VMAX)
    ax.set_title(f"Layer {layer_idx}", fontsize=8)
    ax.set_yticks([0])
    ax.set_yticklabels(["ft - base"] if col == 0 else [], fontsize=6)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short, rotation=90, fontsize=6)

for idx in range(n_layers, nrows * ncols):
    axes[divmod(idx, ncols)].set_visible(False)

plt.tight_layout(rect=[0, 0, 0.95, 1])
cbar_ax = fig.add_axes([0.96, 0.05, 0.012, 0.88])
fig.colorbar(im, cax=cbar_ax, label="L2 norm")
out2c = os.path.join(HERE, "plot_perlayer_l2norm_by_block_ft_base.png")
plt.savefig(out2c, dpi=150, bbox_inches="tight")
print(f"Saved: {out2c}")
plt.close()


# ── Figure 2d: per-component-type L2 norm across all transformer layers ───────
# Group by component name (strip "model.layers.{idx}." prefix)
component_groups = {}  # component_name -> {layer_idx: param_name}
for name in param_names:
    m = layer_pattern.match(name)
    if m:
        layer_idx = int(m.group(1))
        component = m.group(2)
        component_groups.setdefault(component, {})[layer_idx] = name

n_components = len(component_groups)
ncols = 4
nrows = (n_components + ncols - 1) // ncols

fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 2.5))
fig.suptitle("Per-component L2 norm across transformer layers", fontsize=13)
axes_flat = axes.flat

for ax_idx, component in enumerate(sorted(component_groups.keys())):
    layer_map = component_groups[component]
    layer_indices = sorted(layer_map.keys())
    ax = axes_flat[ax_idx]

    # shape: (3 deltas, n_layers)
    sub = np.array([
        [layer_norms[label][layer_map[li]] for li in layer_indices]
        for label in DELTA_FILES
    ])

    im = ax.imshow(sub, aspect="auto", cmap="viridis")
    plt.colorbar(im, ax=ax, label="L2 norm")
    ax.set_title(component, fontsize=7)
    ax.set_yticks(range(len(DELTA_FILES)))
    ax.set_yticklabels(list(DELTA_FILES.keys()), fontsize=6)
    ax.set_xticks(range(len(layer_indices)))
    ax.set_xticklabels(layer_indices, fontsize=6)
    ax.set_xlabel("Layer index", fontsize=6)

for idx in range(n_components, nrows * ncols):
    axes_flat[idx].set_visible(False)

plt.tight_layout()
out2d = os.path.join(HERE, "plot_bycomponent_l2norm.png")
plt.savefig(out2d, dpi=150, bbox_inches="tight")
print(f"Saved: {out2d}")
plt.close()