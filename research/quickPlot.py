#!/usr/bin/env python3
"""
TSI vs Depth, colored by mouse and marker-shaped by cell_type.
Auto-discovers all_clusters_running_*.csv files in cwd.
Saves: tsi_vs_depth_by_mouse.png / .pdf
"""
import glob
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT_PNG = "tsi_vs_depth_by_mouse.png"
OUT_PDF = "tsi_vs_depth_by_mouse.pdf"

# find CSVs
csv_files = sorted(glob.glob("all_clusters_running_*.csv"))
if len(csv_files) == 0:
    raise FileNotFoundError("No files matching all_clusters_running_*.csv found in cwd.")

# read and combine
dfs = []
for p in csv_files:
    df = pd.read_csv(p)
    df['source_file'] = os.path.basename(p)
    # derive mouse label from filename if not present
    if 'mouse' not in df.columns:
        fname = os.path.basename(p)
        parts = fname.replace(".csv","").split("_")
        mouse_token = next((t for t in parts if t.startswith("if")), None)
        df['mouse'] = mouse_token if mouse_token is not None else fname
    dfs.append(df)
df_all = pd.concat(dfs, ignore_index=True)

# choose tsi column (gated preferred)
if 'tsi_gated' in df_all.columns:
    df_all['tsi_plot'] = pd.to_numeric(df_all['tsi_gated'], errors='coerce')
elif 'tsi_raw' in df_all.columns:
    df_all['tsi_plot'] = pd.to_numeric(df_all['tsi_raw'], errors='coerce')
else:
    raise ValueError("No 'tsi_gated' or 'tsi_raw' column found in CSVs.")

# ensure depth exists
if 'depth' not in df_all.columns:
    raise ValueError("CSV files must contain a 'depth' column (from cluster_info).")
df_all['depth'] = pd.to_numeric(df_all['depth'], errors='coerce')

# filter valid rows
plot_df = df_all[~(df_all['depth'].isna() | df_all['tsi_plot'].isna())].copy()
if plot_df.shape[0] == 0:
    raise RuntimeError("No valid rows to plot after cleaning.")

# Determine fill/open by responsiveness if available, otherwise all filled
if 'is_responsive' in plot_df.columns:
    plot_df['is_responsive'] = plot_df['is_responsive'].astype(bool)
else:
    plot_df['is_responsive'] = True

# mouse colors (distinct per mouse)
unique_mice = sorted(plot_df['mouse'].unique())
color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
mouse_colors = {m: color_cycle[i % len(color_cycle)] for i, m in enumerate(unique_mice)}

# marker for cell types
marker_map = {
    'RS': 'o',
    'FS': 's',
    'Intermediate': '^'
}
plot_df['cell_type'] = plot_df.get('cell_type').fillna('Unknown')

# plotting parameters
fig, ax = plt.subplots(figsize=(7,10))
marker_size = 140
edge_lw = 0.9
alpha = 0.9

# Slight horizontal jitter per mouse to reduce overplotting (tiny)
jitter_amp = 0.01 * max(1.0, plot_df['tsi_plot'].abs().max())

# Plot by mouse, then by cell_type
for mouse in unique_mice:
    sub_mouse = plot_df[plot_df['mouse'] == mouse]
    if sub_mouse.shape[0] == 0:
        continue
    color = mouse_colors[mouse]
    # within this mouse, plot each cell_type
    for ct in sorted(sub_mouse['cell_type'].unique()):
        sub = sub_mouse[sub_mouse['cell_type'] == ct]
        if sub.shape[0] == 0:
            continue
        mshape = marker_map.get(ct, 'o')
        # split by responsiveness for open vs filled
        sig = sub[sub['is_responsive'] == True]
        nonsig = sub[sub['is_responsive'] == False]

        # add a tiny jitter so different mice with identical tsi don't perfectly overlap
        jitter = np.random.default_rng(abs(hash(mouse)) % (2**31)).normal(loc=0.0, scale=jitter_amp, size=len(sub))
        tsi_vals = sub['tsi_plot'].values + jitter
        depths = sub['depth'].values

        # filled (responsive)
        if len(sig) > 0:
            idx = sig.index
            tsi_sig = sig['tsi_plot'].values + np.random.default_rng(abs(hash(mouse)) % (2**31)).normal(0, jitter_amp, size=len(sig))
            ax.scatter(tsi_sig, sig['depth'].values,
                       s=marker_size, c=color, marker=mshape,
                       edgecolors='k', linewidths=edge_lw, alpha=alpha, zorder=4)

        # open (non-responsive)
        if len(nonsig) > 0:
            idx2 = nonsig.index
            tsi_nonsig = nonsig['tsi_plot'].values + np.random.default_rng((abs(hash(mouse))+1) % (2**31)).normal(0, jitter_amp, size=len(nonsig))
            ax.scatter(tsi_nonsig, nonsig['depth'].values,
                       s=marker_size, facecolors='none', edgecolors=color, marker=mshape,
                       linewidths=edge_lw, alpha=alpha, zorder=3)

# vertical zero line
ax.axvline(0.0, color='0.15', linewidth=2.0, zorder=2)

# aesthetics
ax.set_xlabel("TSI ((R-B)-(S-B))/((R+B)+(S+B))", fontsize=13)
ax.set_ylabel("Depth (µm)", fontsize=13)
ax.set_title(f"TSI vs Depth — combined (n={len(plot_df)})", fontsize=16)
ax.invert_yaxis()
ax.grid(True, linestyle='--', alpha=0.35)
ax.tick_params(axis='both', which='major', labelsize=11)

# x limits breathing room
xmin = min(plot_df['tsi_plot'].min(), -1.0) - 0.08
xmax = max(plot_df['tsi_plot'].max(), 1.0) + 0.08
ax.set_xlim(xmin, xmax)

# Legend 1: mouse colors
mouse_handles = [Line2D([0], [0], marker='o', color='w', label=m,
                        markerfacecolor=mouse_colors[m], markersize=10) for m in unique_mice]
leg1 = ax.legend(handles=mouse_handles, title='mouse', loc='upper right')
ax.add_artist(leg1)

# Legend 2: cell type (marker shapes)
ct_unique = sorted(plot_df['cell_type'].unique())
ct_handles = [Line2D([0], [0], marker=marker_map.get(ct, 'o'), color='k', label=ct,
                     markerfacecolor='w', markersize=10) for ct in ct_unique]
leg2 = ax.legend(handles=ct_handles, title='cell_type', loc='lower right')
leg2.get_frame().set_edgecolor('0.6')

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=300)
plt.savefig(OUT_PDF, dpi=300)
print(f"Saved {OUT_PNG} and {OUT_PDF} — plotted {len(plot_df)} units from {len(csv_files)} file(s).")
plt.show()
