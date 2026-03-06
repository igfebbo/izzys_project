import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

# 1. Setup paths and parameters
files = [
    "/mnt/multiverse/homes/izzy/data/if31/day_1/analysis_1/if31_TSI_analysis.pkl",
    #"/mnt/multiverse/homes/izzy/data/if47/day_1/analysis_1/if47_TSI_analysis.pkl",
    #"/mnt/multiverse/homes/izzy/data/if48/day_1/analysis_1/if48_TSI_analysis.pkl"
]

# Extract mouse ID from the first active file for naming
input_filename = os.path.basename(files[0])
mouse_id = input_filename.split('_')[0]

# Saving to a specific results folder
output_folder = "/mnt/multiverse/homes/izzy/data/results_plots/"
os.makedirs(output_folder, exist_ok=True)

save_path = os.path.join(output_folder, f"{mouse_id}_shanks.mp4")

colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
num_bins = 20  # 4 seconds / 200ms

# Create side-by-side subplots for dual shanks
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 9), sharey=True)
axs = [ax1, ax2]

# First pass to find global max depth for axis sizing
max_depth = 800 # Default fallback
temp_depths = []
for f_path in files:
    if os.path.exists(f_path):
        with open(f_path, "rb") as f:
            d = pickle.load(f)
            for info in d['cluster_data'].values():
                if info.get('depth') is not None:
                    temp_depths.append(info['depth'])
if temp_depths:
    max_depth = max(temp_depths) + 50 # Add a small buffer

for i, ax in enumerate(axs):
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(0, max_depth)
    ax.invert_yaxis()
    ax.axvline(0, color='black', lw=1, ls='--')
    ax.set_xlabel("TSI (← Smooth | Rough →)")
    ax.set_title(f"Shank {i+1}")
    if i == 0:
        ax.set_ylabel("Depth (μm)")

fig.suptitle(f"TSI vs Depth | {mouse_id} | Time: 0ms", fontsize=16)

# Data storage structures
# mouse_data_list[mouse_idx][shank_idx] = list of clusters
mouse_data_shanks = [] 
# sig_scatters[mouse_idx][shank_idx] = Scatter object
sig_scatters_shanks = []
nonsig_scatters_shanks = []

for i, f_path in enumerate(files):
    with open(f_path, "rb") as f:
        d = pickle.load(f)
    
    # Initialize mouse structure
    mouse_shanks = [[], []] 
    mouse_sig_scatters = []
    mouse_nonsig_scatters = []
    
    for cid, info in d['cluster_data'].items():
        if info['status'] == 'responsive':
            # Map bin_idx to (tsi_value, is_selective_bool)
            bin_map = {b['bin_idx']: (b['tsi'], b['is_selective']) for b in info['bin_tsi_details']}
            
            # Determine which shank (1.0 or 2.0 mapped to index 0 or 1)
            # Default to shank 0 if not found or if IDs are different
            s_val = info.get('shank', 1.0)
            s_idx = 0 if s_val <= 1.0 else 1
            
            mouse_shanks[s_idx].append({'depth': info['depth'], 'bin_map': bin_map})
    
    mouse_data_shanks.append(mouse_shanks)
    
    # Create scatters for each shank for this mouse
    for s_idx in range(2):
        # Solid dots for significant bins
        mouse_sig_scatters.append(axs[s_idx].scatter([], [], color=colors[i], alpha=0.9, edgecolors='none', label=f"{d['mouse']} (Sig)"))
        # Open dots (facecolor='none') for non-significant bins
        mouse_nonsig_scatters.append(axs[s_idx].scatter([], [], facecolor='none', edgecolors=colors[i], alpha=0.6, label=f"{d['mouse']} (NS)"))

    sig_scatters_shanks.append(mouse_sig_scatters)
    nonsig_scatters_shanks.append(mouse_nonsig_scatters)

ax1.legend(loc='upper right', fontsize='x-small', ncol=1)
ax2.legend(loc='upper right', fontsize='x-small', ncol=1)

# 3. Update Function
def update(frame):
    current_time_ms = frame * 200
    fig.suptitle(f"TSI vs Depth | {mouse_id} | Time: {current_time_ms}ms to {current_time_ms+200}ms", fontsize=16)
    
    all_updated = []
    
    for i, shanks in enumerate(mouse_data_shanks):
        # shanks = [[clusters_sh1], [clusters_sh2]]
        for s_idx in range(2):
            sig_x, sig_y = [], []
            ns_x, ns_y = [], []
            
            for c in shanks[s_idx]:
                data = c['bin_map'].get(frame)
                if data is not None:
                    tsi, is_sig = data
                    if is_sig:
                        sig_x.append(tsi)
                        sig_y.append(c['depth'])
                    else:
                        ns_x.append(tsi)
                        ns_y.append(c['depth'])
            
            s_scatter = sig_scatters_shanks[i][s_idx]
            ns_scatter = nonsig_scatters_shanks[i][s_idx]
            
            s_scatter.set_offsets(np.c_[sig_x, sig_y] if sig_x else np.empty((0, 2)))
            ns_scatter.set_offsets(np.c_[ns_x, ns_y] if ns_x else np.empty((0, 2)))
            
            all_updated.extend([s_scatter, ns_scatter])
    
    return all_updated

# 4. Save
writer = FFMpegWriter(fps=3)
ani = plt.matplotlib.animation.FuncAnimation(fig, update, frames=num_bins, blit=True)

print(f"Saving animation to {save_path}...")
ani.save(save_path, writer=writer)
plt.close()

print(f"Success! Animation saved as {os.path.basename(save_path)}!")