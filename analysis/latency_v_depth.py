import pickle
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

# --- Define Exclusion List (Manual Curation) and probe shift ---
exclude_cids = []
shift = 0       # Update once layer alignment is confirmed from histology
max_yc = 1425.0  # Maximum yc value in probe map (tip = yc~0, top = yc=1425)

# Load the data
file_path = "/home/izzy/data/results_plots/cortex/if53_day_1_laser_results.pkl"
with open(file_path, 'rb') as f:
    data = pickle.load(f)

# 2. Extract Data with 50ms Latency Cutoff
plot_rows = []
for cid, info in data.items():
    depth = info['depth']
    dr = info['dose_response']
    
    # Collect all latencies and peak magnitudes across blocks
    latencies = [stats.get('latency_ms') for stats in dr.values() if stats.get('latency_ms') is not None]
    peaks = [stats.get('peak_delta_hz', 0) for stats in dr.values() if stats.get('latency_ms') is not None]
    
    if latencies:
        avg_lat = np.mean(latencies)
        # --- RE-IMPLEMENTED 50MS CUTOFF ---
        if avg_lat <= 50:
            plot_rows.append({
                'cid': cid, 
                'depth': depth,
                'cortical_depth': (max_yc - depth) - shift,
                'avg_latency': avg_lat,
                'avg_peak_hz': np.mean(peaks)
            })

df = pd.DataFrame(plot_rows)

# --- 2. Filter out Curated Clusters ---
# This removes any CID that is in your 'exclude_cids' list
original_count = len(df)
df = df[~df['cid'].isin(exclude_cids)].reset_index(drop=True)
removed_count = original_count - len(df)

print(f"Removed {removed_count} manually curated clusters. {len(df)} clusters remaining.")

# 3. Define Layers based strictly on Table
# Base table values (0-1366um)
# L6 total is 1006 to 1366. L6a is the top 80% (288um), L6b is the bottom 20% (72um).
atlas_layers = [
    {"name": "L1",   "top": 0,    "bottom": 141},
    {"name": "L2/3", "top": 141,  "bottom": 419},
    {"name": "L4",   "top": 419,  "bottom": 626},
    {"name": "L5a",  "top": 626,  "bottom": 733},
    {"name": "L5b",  "top": 733,  "bottom": 1006},
    {"name": "L6a",  "top": 1006, "bottom": 1294},
    {"name": "L6b",  "top": 1294, "bottom": 1366},
]

## Apply the global +60um shift to all boundaries
#for l in atlas_layers:
#    l['top'] += shift
#    l['bottom'] += shift

# 4. Create the Figure
fig, ax = plt.subplots(figsize=(11, 9))

# Draw Shaded Regions (Full L1-L6 profile)
for i, l in enumerate(atlas_layers):
    # Alternating colors for visual clarity
    color = "#fcfcfc" if i % 2 == 0 else "#f1f1f1"
    ax.axhspan(l['top'], l['bottom'], color=color, alpha=1.0, zorder=0)
    # Layer labels on the right edge
    ax.text(35, (l['top'] + l['bottom']) / 2, l['name'], 
            va='center', fontweight='bold', color='black', fontsize=20)

# Plot clusters
scatter = ax.scatter(
    df['avg_latency'], 
    df['cortical_depth'], 
    c=df['avg_peak_hz'], 
    cmap=sns.color_palette("mako", as_cmap=True), 
    vmin=0,
    vmax=25,
    s=90, 
    alpha=0.85, 
    edgecolors='black', 
    linewidth=0.5, 
    zorder=3
)

# Format Axes
ax.invert_yaxis()
ax.tick_params(axis='both', which='major', labelsize=20)
ax.set_ylim(1400, -20) # Showing from the very surface down to L6b/WM
ax.set_xlim(-2, 40)    # Focus window on 0-50ms
ax.set_xlabel('Average Latency (ms)', fontweight='bold', fontsize=20, labelpad=20)
ax.set_ylabel('Cortical Depth ($\mu$m)', fontweight='bold', fontsize=20, labelpad=20)
#ax.set_title(f'Optogenetic Ntrsr1 stimulation provides cortical layer map', fontsize=30)

# Colorbar
cbar = plt.colorbar(scatter, ax=ax)
cbar.ax.tick_params(labelsize=20)
cbar.set_label('Avg Peak Magnitude ($\Delta$ Hz)', fontweight='bold', fontsize=20)

plt.grid(True, linestyle=':', alpha=0.3, zorder=1)
plt.tight_layout()

# 5. Save the final products
save_path = "/home/izzy/data/results_plots/cortex/if53_day_1_opto_layer_map.png"
plt.savefig(save_path, dpi=300, bbox_inches='tight')

print(f"Final plot saved: {save_path}")
plt.show()

# --- ADD THIS TO THE END OF YOUR SCRIPT ---

# 6. Print Summary Table to Terminal
print("\n" + "="*50)
print(f"RESPONSIVE CLUSTERS (if53 Day 1 | Shift: +{shift}µm)")
print("="*50)

# Sort by depth so the list matches the vertical order of your plot
df_sorted = df.sort_values('depth').reset_index(drop=True)

# Select only the most relevant columns for manual checking
summary_df = df_sorted[['cid', 'depth', 'avg_latency', 'avg_peak_hz']]

# Display the full list (adjusting pandas display settings to see everything)
with pd.option_context('display.max_rows', None, 'display.precision', 2):
    print(summary_df)

print("="*50)
print(f"Total Clusters: {len(df_sorted)}")