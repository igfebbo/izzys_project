#!/usr/bin/env python3
"""
animate_tsi_by_time.py

Make an animation of TSI (x) vs Depth (y) over time frames (bins).
Reads CSVs matching all_clusters_running_*.csv that contain:
 - tsi_by_bin_repr  (JSON list)
 - bin_centers_repr (JSON list)
 - depth (numeric)
 - mouse (string) OR derive mouse from filename

Saves: tsi_depth_animation.mp4
"""
import glob, json, math, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle

# ----------------- User params -----------------
CSV_GLOB = "all_clusters_running_*.csv"
OUT_MP4 = "tsi_depth_animation.mp4"
FPS = 6                      # frames per second of output
MARKER_SIZE = 110
L4_RANGE = (350.0, 550.0)    # default µm band to shade as layer 4 (change to yours!)
SHOW_MEAN_TRACE = True       # overlay mean TSI(t) per mouse as inset
COLORMAP = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # cycle for mice
# ------------------------------------------------

files = sorted(glob.glob(CSV_GLOB))
if len(files) == 0:
    raise SystemExit(f"No CSVs found matching: {CSV_GLOB}")

# gather data per mouse
rows = []
mouse_order = []
for i, p in enumerate(files):
    df = pd.read_csv(p)
    # if file has a 'mouse' column use it, else derive from filename
    derived_mouse = os.path.basename(p).replace(".csv", "").split("all_clusters_running_")[-1]
    if 'mouse' in df.columns:
        mname = df['mouse'].dropna().unique().tolist()
        mouse = mname[0] if len(mname) > 0 else derived_mouse
    else:
        mouse = derived_mouse
    if mouse not in mouse_order:
        mouse_order.append(mouse)

    for _, r in df.iterrows():
        # decode tsi_by_bin_repr (fall back to tsi_by_bin or empty)
        tsi_json = None
        for key in ('tsi_by_bin_repr', 'tsi_by_bin', 'tsi_by_bin_repr'):
            if key in df.columns:
                tsi_json = r.get(key)
                break
        if tsi_json is None or (isinstance(tsi_json, float) and math.isnan(tsi_json)):
            continue
        try:
            tsi_list = json.loads(tsi_json) if isinstance(tsi_json, str) else tsi_json
        except Exception:
            # sometimes the column name might be 'tsi_by_bin' already json string
            try:
                tsi_list = json.loads(str(tsi_json))
            except Exception:
                tsi_list = []

        # decode centers (try couple of names)
        centers_json = None
        for key in ('bin_centers_repr', 'tsi_bin_centers_repr', 'bin_centers'):
            if key in df.columns:
                centers_json = r.get(key)
                break
        if centers_json is None or (isinstance(centers_json, float) and math.isnan(centers_json)):
            # fallback: infer uniform centers across resp window
            # assume resp window 1.0-5.0 s (adjust if different)
            resp_win = (1.0, 5.0)
            n = len(tsi_list)
            if n > 0:
                step = (resp_win[1] - resp_win[0]) / n
                centers = [resp_win[0] + (j + 0.5) * step for j in range(n)]
            else:
                centers = []
        else:
            try:
                centers = json.loads(centers_json) if isinstance(centers_json, str) else centers_json
            except Exception:
                centers = []

        # sanity: only keep if centers length == tsi length (or centers empty we infer)
        if len(centers) != len(tsi_list):
            # try to infer if centers empty
            if len(centers) == 0 and len(tsi_list) > 0:
                resp_win = (1.0, 5.0)
                n = len(tsi_list)
                step = (resp_win[1] - resp_win[0]) / n
                centers = [resp_win[0] + (j + 0.5) * step for j in range(n)]
            else:
                # pad/trim to match
                minlen = min(len(centers), len(tsi_list))
                tsi_list = tsi_list[:minlen]
                centers = centers[:minlen]

        depth = r.get('depth', np.nan)
        if isinstance(depth, str):
            try:
                depth = float(depth)
            except Exception:
                depth = np.nan

        rows.append({
            'mouse': mouse,
            'depth': float(depth) if not (depth is None or (isinstance(depth, float) and np.isnan(depth))) else np.nan,
            'tsi_by_bin': [None if x is None else float(x) for x in tsi_list],
            'centers': [None if x is None else float(x) for x in centers],
        })

# build a common time axis (union of all centers); use the most common centers sequence
all_centers = []
for r in rows:
    if r['centers']:
        all_centers.append(tuple(round(x,4) for x in r['centers']))
# pick the most frequent centers sequence if available
if len(all_centers) == 0:
    raise SystemExit("No bin centers found anywhere — can't animate.")
from collections import Counter
best_centers_tuple = Counter(all_centers).most_common(1)[0][0]
time_centers = list(best_centers_tuple)
n_frames = len(time_centers)

# prepare per-frame data lists
per_frame_points = []   # each entry: list of (x, y, mouse_index)
for frame_i in range(n_frames):
    pts = []
    for r in rows:
        if not r['centers']:
            continue
        # find index in r['centers'] matching this global center (allow tiny tol)
        # pick nearest center
        try:
            cent_arr = np.array([float(x) for x in r['centers']])
        except Exception:
            continue
        diffs = np.abs(cent_arr - time_centers[frame_i])
        idx = int(np.argmin(diffs))
        if diffs[idx] > 1e-6:  # if mismatch huge, skip
            # still allow small mismatches
            pass
        tsi_val = r['tsi_by_bin'][idx] if idx < len(r['tsi_by_bin']) else None
        if tsi_val is None or (isinstance(tsi_val, float) and math.isnan(tsi_val)):
            continue
        depth = r['depth']
        if depth is None or (isinstance(depth, float) and math.isnan(depth)):
            continue
        # determine mouse index (color)
        midx = mouse_order.index(r['mouse']) if r['mouse'] in mouse_order else 0
        pts.append((float(tsi_val), float(depth), midx))
    per_frame_points.append(pts)

# precompute axis limits
all_tsi_vals = [p[0] for frame in per_frame_points for p in frame]
xmin = min(-1.0, np.nanmin(all_tsi_vals) if len(all_tsi_vals)>0 else -1.0) - 0.05
xmax = max(1.0, np.nanmax(all_tsi_vals) if len(all_tsi_vals)>0 else 1.0) + 0.05
all_depths = [p[1] for frame in per_frame_points for p in frame]
ymin = min(all_depths) - 20 if len(all_depths)>0 else 0
ymax = max(all_depths) + 20 if len(all_depths)>0 else 1000

# figure
fig, ax = plt.subplots(figsize=(7,10))
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymax, ymin)  # invert y (depth increases downward)
ax.set_xlabel("TSI ((R-B)-(S-B))/((R-B)+(S-B))")
ax.set_ylabel("Depth (µm)")
ax.set_title("TSI vs Depth over time")

# layer 4 shading
l4_lo, l4_hi = L4_RANGE
rect = Rectangle((xmin, l4_lo), xmax - xmin, (l4_hi - l4_lo),
                 facecolor='0.85', edgecolor=None, zorder=0)
ax.add_patch(rect)
ax.text(xmin + 0.02*(xmax-xmin), l4_lo + 0.02*(l4_hi-l4_lo), "Layer 4", fontsize=10, va='bottom')

# scatter artists per mouse (we'll update data each frame)
mouse_handles = []
for i, m in enumerate(mouse_order):
    h = ax.scatter([], [], s=MARKER_SIZE, alpha=0.9, label=m,
                   c=[COLORMAP[i % len(COLORMAP)]], edgecolors='k', linewidths=0.6, zorder=3)
    mouse_handles.append(h)

ax.legend(loc='upper right')

# optional inset for mean traces per mouse
if SHOW_MEAN_TRACE:
    inset_ax = fig.add_axes([0.62, 0.08, 0.33, 0.22])  # x0,y0,w,h
    inset_ax.set_title("Mean TSI(t) per mouse")
    inset_ax.set_xlabel("time (s)")
    inset_ax.set_ylabel("mean TSI")
    inset_ax.set_xlim(min(time_centers), max(time_centers))
    inset_ax.set_ylim(xmin, xmax)
    mean_lines = []
    for i,m in enumerate(mouse_order):
        ln, = inset_ax.plot([], [], lw=2, label=m, color=COLORMAP[i % len(COLORMAP)])
        mean_lines.append(ln)
    inset_ax.legend(fontsize=8)

# animation update
def update(frame):
    pts = per_frame_points[frame]
    # group by mouse
    for midx, h in enumerate(mouse_handles):
        xs = [p[0] for p in pts if p[2] == midx]
        ys = [p[1] for p in pts if p[2] == midx]
        if len(xs) == 0:
            h.set_offsets(np.empty((0,2)))
        else:
            h.set_offsets(np.column_stack([xs, ys]))
    # update inset mean traces
    if SHOW_MEAN_TRACE:
        # compute means per mouse across all units that have data this frame
        for midx, ln in enumerate(mean_lines):
            # gather all frames' per-mouse average for plotting up to current frame
            mean_vals = []
            times = time_centers[:frame+1]
            for t_i in range(frame+1):
                pts_t = per_frame_points[t_i]
                vals = [p[0] for p in pts_t if p[2] == midx]
                mean_vals.append(np.mean(vals) if len(vals)>0 else np.nan)
            ln.set_data(times, mean_vals)
    ax.set_title(f"TSI vs Depth — t = {time_centers[frame]:.2f} s (frame {frame+1}/{n_frames})")
    return mouse_handles + (mean_lines if SHOW_MEAN_TRACE else [])

anim = FuncAnimation(fig, update, frames=n_frames, interval=1000/FPS, blit=False)

# save
print("Saving animation (this may take a moment)...")
anim.save(OUT_MP4, fps=FPS, dpi=200, writer='ffmpeg')
print("Saved:", OUT_MP4)
plt.close(fig)
