import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import sem

# 1. Setup paths and parameters
# Update to use the NEW full_trial pkl files created by the user
files = [
    "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl",
    "/home/izzy/data/if33/day_1/analysis_1/if33_TSI_full_trial.pkl"
]

output_folder = "/home/izzy/data/results_plots/"
os.makedirs(output_folder, exist_ok=True)

# if31: Blue, if33: Orange
colors = ['#1f77b4', '#ff7f0e']
mice_labels = ['if31', 'if33']
styles = ['-', '--'] # Solid for Shank 1, Dashed for Shank 2

ANALYSIS_START_MS = -1000 # The window now starts 1s before stimulus

# 2. Data Processing
# Structure: plot_data[mouse_idx][shank_idx][bin_idx] = {'sig': [abs_tsis]}
plot_data = []

for f_path in files:
    if not os.path.exists(f_path):
        print(f"Warning: {f_path} not found.")
        plot_data.append(None)
        continue
    
    with open(f_path, "rb") as f:
        d = pickle.load(f)
    
    shanks_bins = [{}, {}]
    
    for cid, info in d['cluster_data'].items():
        if info.get('is_responsive') and info.get('bin_tsi_details'):
            s_val = info.get('shank', 0)
            s_idx = 0 if s_val <= 1.0 else 1
            
            for bin_info in info['bin_tsi_details']:
                b_idx = bin_info['bin_idx']
                abs_tsi = abs(bin_info['tsi'])
                is_sig = bin_info.get('is_selective', False)
                
                if b_idx not in shanks_bins[s_idx]:
                    shanks_bins[s_idx][b_idx] = {'sig': []}
                
                if is_sig:
                    shanks_bins[s_idx][b_idx]['sig'].append(abs_tsi)
                
    plot_data.append(shanks_bins)

# 3. Plotting |TSI| Magnitude over time
save_path_tsi = os.path.join(output_folder, "temporal_abs_tsi_vpm.png")
plt.figure(figsize=(10, 6))

for m_idx, shanks in enumerate(plot_data):
    if shanks is None: continue
    
    mouse_id = mice_labels[m_idx]
    color = colors[m_idx]
    
    for s_idx in range(2):
        bins = sorted(shanks[s_idx].keys())
        if not bins: continue
        
        times = [ANALYSIS_START_MS + (b * 200) for b in bins]
        
        means = []
        sems_list = []
        valid_times = []
        
        for i, b in enumerate(bins):
            vals = shanks[s_idx][b]['sig']
            if vals:
                means.append(np.mean(vals))
                sems_list.append(sem(vals) if len(vals) > 1 else 0)
                valid_times.append(times[i])
        
        if valid_times:
            label = f"{mouse_id} Shank {s_idx+1}"
            plt.plot(valid_times, means, label=label, color=color, linestyle=styles[s_idx], marker='o', markersize=4)
            plt.fill_between(valid_times, 
                             np.array(means) - np.array(sems_list), 
                             np.array(means) + np.array(sems_list), 
                             color=color, alpha=0.1)

plt.axvline(0, color='black', linestyle='--', alpha=0.5)
plt.xlabel("Time (ms)")
plt.ylabel("Mean |TSI| (Significant Units Only)")
plt.title("Population Texture Selectivity Magnitude Over Time")
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='best')
plt.ylim(0, 1.0)
plt.tight_layout()
print(f"Saving TSI plot to {save_path_tsi}...")
plt.savefig(save_path_tsi)
plt.close()

# 4. Plotting Recruitment (Count) over time
save_path_rec = os.path.join(output_folder, "recruitment_vpm.png")
plt.figure(figsize=(10, 6))

for m_idx, shanks in enumerate(plot_data):
    if shanks is None: continue
    
    mouse_id = mice_labels[m_idx]
    color = colors[m_idx]
    
    for s_idx in range(2):
        bins = sorted(shanks[s_idx].keys())
        if not bins: continue
        
        times = [ANALYSIS_START_MS + (b * 200) for b in bins]
        counts = [len(shanks[s_idx][b]['sig']) for b in bins]
        
        label = f"{mouse_id} Shank {s_idx+1}"
        plt.plot(times, counts, label=label, color=color, linestyle=styles[s_idx], marker='s', markersize=4)

plt.axvline(0, color='black', linestyle='--', alpha=0.5)
plt.xlabel("Time (ms)")
plt.ylabel("Number of Significantly Selective Cells")
plt.title("Population Recruitment Over Time")
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='best')
plt.tight_layout()
print(f"Saving Recruitment plot to {save_path_rec}...")
plt.savefig(save_path_rec)
plt.close()

print(f"Success! Final plots saved:\n - {os.path.basename(save_path_tsi)}\n - {os.path.basename(save_path_rec)}")
