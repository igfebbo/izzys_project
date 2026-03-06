import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. Config
VPM_MICE = [
    {'mouse': 'if31', 'day': 1},
    {'mouse': 'if33', 'day': 1}
]
POM_MICE = [
    {'mouse': 'kl15', 'day': 1},
    {'mouse': 'kl16', 'day': 1},
    {'mouse': 'kl17', 'day': 1}
]

OUTPUT_DIR = "/home/izzy/data/results_plots/thalamus/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXT_SAGE = '#3D5A5A'
EXT_PINK = '#A64D54'
EXT_NAVY = '#0E2346'
EXT_WHITE = '#FFFFFF'

def get_spike_matrix_path(mouse, day):
    # Standard local
    p = f"/home/izzy/data/{mouse}/day_{day}/analysis_1/{mouse}_day_{day}_SpikeMatrices.mat"
    if os.path.exists(p): return p
    # v7.3 local (for if31 etc)
    p = f"/home/izzy/data/{mouse}/day_{day}/analysis_1/{mouse}_day_{day}_SpikeMatrices_v7.3.mat"
    if os.path.exists(p): return p
    
    # Standard multiverse
    p = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_{day}/analysis_1/{mouse}_day_{day}_SpikeMatrices.mat"
    if os.path.exists(p): return p
    
    # Kathi's POm (multiverse/kathi/data/...) - Check analysis_1 through 5
    for rec in range(1, 6):
        p = f"/mnt/multiverse/homes/kathi/data/{mouse}/day_{day}/analysis_{rec}/{mouse}_SpikeMatrices.mat"
        if os.path.exists(p): return p

    return None

def _decode_string(ref, f):
    try:
        obj = f[ref]
        # Handle object array (array of references)
        if obj.dtype == 'object':
            labels = []
            for item in obj[:].flatten():
                labels.append(_decode_string(item, f))
            return " ".join(labels)
        # Handle char array (u2 or u1)
        return "".join(chr(c) for c in obj[:].flatten())
    except:
        return ""

def calculate_rates(mice_list):
    rates = []
    
    for m in mice_list:
        mouse = m['mouse']
        day = m['day']
        sm_path = get_spike_matrix_path(mouse, day)
        
        if not sm_path:
            print(f"Skipping {mouse}: SpikeMatrices not found.")
            continue
            
        print(f"Processing {mouse}...")
        
        try:
            with h5py.File(sm_path, 'r') as f:
                sm = f['SpikeMatrices']
                
                # --- A. Universal Cluster ID Loading ---
                idx_to_cid = {}
                if 'ClusterID' in sm:
                    cids_ds = sm['ClusterID']
                    n_cids = cids_ds.shape[0] if getattr(cids_ds, 'shape', None) else 0
                    for i in range(n_cids):
                        try:
                            ref = cids_ds[i, 0] if getattr(cids_ds, 'ndim', 0) > 1 else cids_ds[i]
                            obj = f[ref]
                            val_arr = np.asarray(obj).flatten()
                            if val_arr.size > 0:
                                idx_to_cid[i] = int(val_arr[0])
                        except: pass
                
                print(f"  Found {len(idx_to_cid)} clusters")

                # --- B. Detect Schema (Izzy vs Kathi) ---
                schema = 'unknown'
                if 'StructureLabels' in sm:
                    schema = 'izzy'
                elif 'StimulusLabels' in sm:
                    schema = 'kathi'
                
                print(f"  Schema detected: {schema}")
                
                # --- C. Extract Texture Spikes ---
                cluster_spikes = {} # cid -> list of spike arrays
                
                if schema == 'izzy':
                    # Izzy Logic
                    labels_ref = sm['StructureLabels']
                    labels = []
                    for i in range(labels_ref.shape[0]):
                        ref = labels_ref[i, 0] if labels_ref.ndim > 1 else labels_ref[i]
                        labels.append(_decode_string(ref, f))
                    
                    spike_data = sm['Spikes']
                    for c_idx in range(spike_data.shape[0]):
                        if c_idx not in idx_to_cid: continue
                        cid = idx_to_cid[c_idx]
                        cluster_spikes[cid] = []
                        
                        for b_idx in range(spike_data.shape[1]):
                            label = labels[b_idx].lower() if b_idx < len(labels) else ""
                            if 'rough' in label or 'smooth' in label:
                                ref = spike_data[c_idx, b_idx]
                                trials_ref = f[ref]
                                n_trials = max(trials_ref.shape)
                                for t in range(n_trials):
                                    t_ref = trials_ref[t, 0] if trials_ref.ndim > 1 else trials_ref[t]
                                    spikes = np.array(f[t_ref][:].flatten())
                                    cluster_spikes[cid].append(spikes)

                elif schema == 'kathi':
                    # Kathi Logic
                    sl_ds = sm['StimulusLabels']
                    n_blocks = max(sl_ds.shape) if hasattr(sl_ds, 'shape') else 0
                    target_block_idx = -1
                    found_labels = [] 

                    for b in range(n_blocks):
                        try:
                            l_ref = sl_ds[b,0] if getattr(sl_ds,'ndim',0)>1 else sl_ds[b]
                            l_ds = f[l_ref]
                            
                            # l_ds is the block list of stims
                            # Each stim might itself be a list of strings
                            block_labels = []
                            n_stims = max(l_ds.shape)
                            for s in range(n_stims):
                                s_ref = l_ds[s,0] if getattr(l_ds,'ndim',0)>1 else l_ds[s]
                                # Recursively decode whatever is at s_ref
                                block_labels.append(_decode_string(s_ref, f).lower())
                            
                            joined = " ".join(block_labels)
                            if 'rough' in joined or 'smooth' in joined:
                                target_block_idx = b
                                found_labels = block_labels
                                print(f"    Found texture block at index {b}")
                                break
                        except Exception as e: 
                            continue

                    if target_block_idx != -1:
                        spike_mat_ds = sm['SpikeMatrix']
                        n_clusters_in_mat = spike_mat_ds.shape[0] if hasattr(spike_mat_ds, 'shape') else 0
                        
                        for c_idx in range(min(len(idx_to_cid), n_clusters_in_mat)):
                            cid = idx_to_cid.get(c_idx, c_idx)
                            cluster_spikes[cid] = []
                            try:
                                row_ref = spike_mat_ds[c_idx, 0] if spike_mat_ds.ndim > 1 else spike_mat_ds[c_idx]
                                row = f[row_ref]
                                block_ref = row[target_block_idx, 0] if row.ndim > 1 else row[target_block_idx]
                                block = f[block_ref]
                                
                                n_stims = max(block.shape)
                                for s in range(n_stims):
                                    label = found_labels[s].lower() if s < len(found_labels) else ""
                                    if 'rough' in label or 'smooth' in label:
                                        t_ref = block[s, 0] if block.ndim > 1 else block[s]
                                        spikes = np.array(f[t_ref][:].flatten())
                                        cluster_spikes[cid].append(spikes)
                            except Exception as e:
                                pass
                        
                        print(f"    Extracted spikes for {len(cluster_spikes)} clusters")

                # --- D. Calculate Rate ---
                # Data is a dense binary vector at 30kHz (0=no spike, 1=spike)
                FS = 30000.0 
                
                for cid, trials in cluster_spikes.items():
                    if not trials: continue
                    
                    # Flatten all blocks/trials for this cluster
                    # trials is a list of arrays (blocks)
                    # Sum of 1s = spike count
                    total_spikes = sum(np.sum(t) for t in trials)
                    
                    # Total samples / FS = total time in seconds
                    total_samples = sum(len(t) for t in trials)
                    total_time = total_samples / FS
                    
                    if total_time > 0:
                        rates.append(total_spikes / total_time)
                        
        except Exception as e:
            print(f"Error processing {mouse}: {e}")
            import traceback
            traceback.print_exc()
            
    return rates

def plot_histogram(values, color, title, filename):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor(EXT_WHITE)
    ax.set_facecolor(EXT_WHITE)

    if values:
        print(f"DEBUG: {title} - N={len(values)}, Min={np.min(values):.2f}, Max={np.max(values):.2f}, Mean={np.mean(values):.2f}")
    else:
        print(f"DEBUG: {title} - No values found.")

    sns.histplot(values, binwidth=2, color=color, edgecolor=EXT_WHITE, stat='percent', ax=ax)

    # Allow autoscaling but keep 0 start
    ax.set_xlim(left=0)
    # ax.set_xlim(0, 60) # Disabled to see full range
    # ax.set_ylim(0, 30) # Removed fixed limit to see data
    ax.set_xlabel("Firing Rate during Texture (Hz)", fontweight='bold', fontsize=14)
    ax.set_ylabel("Percent of Neurons", fontweight='bold', fontsize=14)
    ax.set_title(title, fontweight='bold', color=EXT_NAVY, fontsize=16)
    
    if values:
        mean_val = np.mean(values)
        ax.axvline(mean_val, color=EXT_NAVY, linestyle='--', linewidth=2, label=f'Mean: {mean_val:.1f} Hz')
        ax.legend()
    else:
        print(f"Warning: No values to plot for {title}")

    # Spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"Saved {filename}")

# Run
print("Calculating VPM Rates...")
vpm_rates = calculate_rates(VPM_MICE)
plot_histogram(vpm_rates, EXT_SAGE, "VPM Responsiveness", f"{OUTPUT_DIR}/VPM_Rate_Distribution.png")

print("Calculating POm Rates...")
pom_rates = calculate_rates(POM_MICE)
plot_histogram(pom_rates, EXT_PINK, "POm Responsiveness", f"{OUTPUT_DIR}/POm_Rate_Distribution.png")
