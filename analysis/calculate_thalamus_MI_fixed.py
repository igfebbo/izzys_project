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

EXT_SAGE = '#BACDB0'
EXT_PINK = '#C57B75' # Muted Terracotta
EXT_NAVY = '#0E2346'
EXT_WHITE = '#FFFFFF'

FS = 30000
T_ZERO = 30000 # Sample index for T=0 (1 second pre-stim)
WIN_BASE = (0, T_ZERO) # -1.0s to 0.0s (first 30k samples)
WIN_RESP = (T_ZERO, T_ZERO + 60000) # 0.0s to 2.0s post-onset

def get_spike_matrix_path(mouse, day):
    p = f"/home/izzy/data/{mouse}/day_{day}/analysis_1/{mouse}_day_{day}_SpikeMatrices.mat"
    if os.path.exists(p): return p
    p = f"/home/izzy/data/{mouse}/day_{day}/analysis_1/{mouse}_day_{day}_SpikeMatrices_v7.3.mat"
    if os.path.exists(p): return p
    p = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_{day}/analysis_1/{mouse}_day_{day}_SpikeMatrices.mat"
    if os.path.exists(p): return p
    for rec in range(1, 6):
        p = f"/mnt/multiverse/homes/kathi/data/{mouse}/day_{day}/analysis_{rec}/{mouse}_SpikeMatrices.mat"
        if os.path.exists(p): return p
    return None

def _decode_string(ref, f):
    try:
        obj = f[ref]
        if obj.dtype == 'object':
            labels = []
            for item in obj[:].flatten():
                labels.append(_decode_string(item, f))
            return " ".join(labels)
        return "".join(chr(c) for c in obj[:].flatten())
    except: return ""

def calculate_mi(mice_list):
    mi_values = []
    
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
                
                # Load CIDs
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

                # --- Load Valid POm CIDs ---
                valid_cids = None # None means all valid (default for VPM)
                if mouse in ['kl15', 'kl16', 'kl17']:
                    pkl_path = f"/home/izzy/data/kathis_POm_clusters_FDR.0.1/{mouse}_day_1_POm_TSI.pkl"
                    if os.path.exists(pkl_path):
                        import pickle
                        with open(pkl_path, 'rb') as pfile:
                            pdata = pickle.load(pfile)
                            valid_cids = set(pdata.get('cluster_data', {}).keys())
                            print(f"  Filtering to {len(valid_cids)} valid POm clusters from pickle")
                    else:
                        print(f"  WARNING: Pickle file not found for {mouse}, using all clusters.")

                # --- Load Valid VPM CIDs ---
                if mouse in ['if31', 'if33']:
                    # 1. Load CIDs from FDR Pickle
                    pkl_cids = set()
                    pkl_path = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_1/analysis_1/{mouse}_TSI_full_trial_FDR_0.01.pkl"
                    if os.path.exists(pkl_path):
                        import pickle
                        with open(pkl_path, 'rb') as pfile:
                            pdata = pickle.load(pfile)
                            pkl_cids = set(pdata.get('cluster_data', {}).keys())
                    
                    # 2. Load CIDs from Shank (sh) in cluster_info
                    shank_cids = set()
                    ci_path = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_1/results_awake_VPM/phy_output/cluster_info.tsv"
                    if os.path.exists(ci_path):
                        import pandas as pd
                        try:
                            df = pd.read_csv(ci_path, sep='\t')
                            if 'ch' in df.columns:
                                # Filtering for Shank 1 (Channels 32-63)
                                # Inspecting ch range confirms 0-63, but sh is all 0.
                                # Assuming standard mapping: Shank 1 = ch 32-63
                                shank_cids = set(df[df['ch'] >= 32]['cluster_id'])
                                print(f"  Found {len(shank_cids)} clusters on Shank 1 (ch>=32)")
                            else:
                                print("  WARNING: 'ch' column not found in cluster_info.")
                                shank_cids = set(df['cluster_id']) # Fallback
                        except: pass
                    
                    # Intersect
                    if pkl_cids and shank_cids:
                        valid_cids = pkl_cids.intersection(shank_cids)
                        print(f"  Filtering VPM: Pickle={len(pkl_cids)}, Shank0={len(shank_cids)} -> Valid={len(valid_cids)}")
                    elif pkl_cids:
                        valid_cids = pkl_cids
                        print(f"  Filtering VPM: Pickle only -> Valid={len(valid_cids)}")
                    else:
                        print("  WARNING: No valid VPM CIDs found via filter.")

                # Schema & Extraction
                schema = 'kathi' if 'StimulusLabels' in sm else 'izzy'
                cluster_rates = {} # cid -> {'base': [], 'resp': []}
                
                if schema == 'izzy':
                    labels_ref = sm['StructureLabels']
                    labels = [_decode_string(labels_ref[i, 0] if labels_ref.ndim > 1 else labels_ref[i], f) for i in range(labels_ref.shape[0])]
                    spike_data = sm['Spikes']
                    
                    for c_idx in range(spike_data.shape[0]):
                        if c_idx not in idx_to_cid: continue
                        cid = idx_to_cid[c_idx]
                        
                        # Filter POm CIDs if applicable
                        if valid_cids is not None and cid not in valid_cids: continue
                        
                        cluster_rates[cid] = {'base': 0, 'resp': 0, 'count': 0}
                        
                        base_sum = 0
                        resp_sum = 0
                        n_trials_proc = 0
                        
                        for b_idx in range(spike_data.shape[1]):
                            label = labels[b_idx].lower() if b_idx < len(labels) else ""
                            if 'rough' in label or 'smooth' in label:
                                ref = spike_data[c_idx, b_idx]
                                trials_ref = f[ref]
                                
                                try:
                                    mat = f[ref]
                                    if mat.ndim == 2:
                                        # (Samples, Trials)
                                        base_slice = mat[WIN_BASE[0]:WIN_BASE[1], :]
                                        resp_slice = mat[WIN_RESP[0]:WIN_RESP[1], :] # Cap at matrix limit?
                                        
                                        base_sum += np.sum(base_slice)
                                        resp_sum += np.sum(resp_slice)
                                        n_trials_proc += mat.shape[1]
                                except: pass
                        
                        if n_trials_proc > 0:
                            # Rates
                            base_rate = base_sum / (n_trials_proc * 1.0) # 1s baseline
                            resp_rate = resp_sum / (n_trials_proc * 2.0) # 2.0s sustained
                            cluster_rates[cid] = (base_rate, resp_rate)

                elif schema == 'kathi':
                    sl_ds = sm['StimulusLabels']
                    target_block_idx = -1
                    found_labels = [] 
                    for b in range(max(sl_ds.shape)):
                        try:
                            l_ref = sl_ds[b,0] if getattr(sl_ds,'ndim',0)>1 else sl_ds[b]
                            l_ds = f[l_ref]
                            block_labels = []
                            for s in range(max(l_ds.shape)):
                                s_ref = l_ds[s,0] if getattr(l_ds,'ndim',0)>1 else l_ds[s]
                                block_labels.append(_decode_string(s_ref, f).lower())
                            joined = " ".join(block_labels)
                            if 'rough' in joined or 'smooth' in joined:
                                target_block_idx = b
                                found_labels = block_labels
                                break
                        except: continue

                    if target_block_idx != -1:
                        spike_mat_ds = sm['SpikeMatrix']
                        n_clusters_in_mat = spike_mat_ds.shape[0] if hasattr(spike_mat_ds, 'shape') else 0
                        
                        for c_idx in range(min(len(idx_to_cid), n_clusters_in_mat)):
                            cid = idx_to_cid.get(c_idx, c_idx)
                            
                            # Filter POm CIDs
                            if valid_cids is not None and cid not in valid_cids: continue
                            
                            try:
                                row_ref = spike_mat_ds[c_idx, 0] if spike_mat_ds.ndim > 1 else spike_mat_ds[c_idx]
                                row = f[row_ref]
                                block_ref = row[target_block_idx, 0] if row.ndim > 1 else row[target_block_idx]
                                block = f[block_ref]
                                
                                base_sum = 0
                                resp_sum = 0
                                n_trials_proc = 0
                                
                                for s in range(max(block.shape)):
                                    label = found_labels[s].lower() if s < len(found_labels) else ""
                                    if 'rough' in label or 'smooth' in label:
                                        t_ref = block[s, 0] if block.ndim > 1 else block[s]
                                        mat = f[t_ref] # (Samples, Trials)
                                        
                                        if mat.ndim == 2:
                                            # Ensure bounds
                                            limit = mat.shape[0]
                                            b_end = min(WIN_BASE[1], limit)
                                            r_end = min(WIN_RESP[1], limit)
                                            
                                            base_slice = mat[WIN_BASE[0]:b_end, :]
                                            resp_slice = mat[WIN_RESP[0]:r_end, :]
                                            
                                            base_sum += np.sum(base_slice)
                                            resp_sum += np.sum(resp_slice)
                                            n_trials_proc += mat.shape[1]
                                
                                if n_trials_proc > 0:
                                    base_rate = base_sum / (n_trials_proc * 1.0)
                                    resp_rate = resp_sum / (n_trials_proc * 2.0)
                                    cluster_rates[cid] = (base_rate, resp_rate)

                            except: pass

                # --- D. Calculate MI ---
                for cid, (base, resp) in cluster_rates.items():
                    if (resp + base) > 0:
                        mi = abs((resp - base) / (resp + base))
                        mi_values.append(mi)
                        
        except Exception as e:
            print(f"Error processing {mouse}: {e}")
            import traceback
            traceback.print_exc()
            
    return mi_values

def plot_histogram(values, color, title, filename):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor(EXT_WHITE)
    ax.set_facecolor(EXT_WHITE)

    if values:
        print(f"DEBUG: {title} - N={len(values)}, Mean={np.mean(values):.2f}, Min={np.min(values):.2f}, Max={np.max(values):.2f}")

    sns.histplot(values, binwidth=0.05, binrange=(0, 1), color=color, edgecolor=EXT_WHITE, stat='percent', ax=ax)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0, 30) # Fixed Y for comparison
    ax.set_xlabel("Responsiveness Magnitude (|MI|)", fontweight='bold', fontsize=14)
    ax.set_ylabel("Percent of Neurons", fontweight='bold', fontsize=14)
    ax.set_title(title, fontweight='bold', color=EXT_NAVY, fontsize=16)
    
    # Add mean line
    if len(values) > 0:
        mean_val = np.mean(values)
        ax.axvline(mean_val, color=EXT_NAVY, linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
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
print("Calculating VPM MI...")
vpm_mi = calculate_mi(VPM_MICE)
plot_histogram(vpm_mi, EXT_SAGE, "VPM Responsiveness", f"{OUTPUT_DIR}/VPM_MI_Distribution.png")

print("Calculating POm MI...")
pom_mi = calculate_mi(POM_MICE)
plot_histogram(pom_mi, EXT_PINK, "POm Responsiveness", f"{OUTPUT_DIR}/POm_MI_Distribution.png")
