import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import pickle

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
T_ZERO = 30000 # Sample index for T=0
BIN_MS = 1
SAMPLES_PER_BIN = int(FS * BIN_MS / 1000) # 30 samples

WIN_BASE_SAMPLES = (0, T_ZERO) # -1.0s to 0.0s
WIN_SEARCH_SAMPLES = (T_ZERO, T_ZERO + 3000) # 0.0s to 0.1s (100ms search)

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

def calculate_latency(mice_list):
    latencies = []
    
    for m in mice_list:
        mouse = m['mouse']
        day = m['day']
        sm_path = get_spike_matrix_path(mouse, day)
        
        if not sm_path: continue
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

                # --- Filtering Logic ---
                valid_cids = None
                
                # POm Filtering
                if mouse in ['kl15', 'kl16', 'kl17']:
                    pkl_path = f"/home/izzy/data/kathis_POm_clusters_FDR.0.1/{mouse}_day_1_POm_TSI.pkl"
                    if os.path.exists(pkl_path):
                        with open(pkl_path, 'rb') as pfile:
                            pdata = pickle.load(pfile)
                            valid_cids = set(pdata.get('cluster_data', {}).keys())
                            print(f"  POm Filter: {len(valid_cids)} valid clusters")

                # VPM Filtering
                if mouse in ['if31', 'if33']:
                    # 1. Pickle
                    pkl_cids = set()
                    pkl_path = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_1/analysis_1/{mouse}_TSI_full_trial_FDR_0.01.pkl"
                    if os.path.exists(pkl_path):
                        with open(pkl_path, 'rb') as pfile:
                            pdata = pickle.load(pfile)
                            pkl_cids = set(pdata.get('cluster_data', {}).keys())
                    
                    # 2. Shank 1 (Channels >= 32)
                    shank_cids = set()
                    ci_path = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_1/results_awake_VPM/phy_output/cluster_info.tsv"
                    if os.path.exists(ci_path):
                        try:
                            df = pd.read_csv(ci_path, sep='\t')
                            if 'ch' in df.columns:
                                shank_cids = set(df[df['ch'] >= 32]['cluster_id'])
                                print(f"  VPM Shank 1 (ch>=32): {len(shank_cids)} clusters")
                            else:
                                shank_cids = set(df['cluster_id'])
                        except: pass
                    
                    if pkl_cids:
                        if shank_cids: valid_cids = pkl_cids.intersection(shank_cids)
                        else: valid_cids = pkl_cids
                        print(f"  VPM Filter: {len(valid_cids)} valid clusters")
                    else:
                        print("  WARNING: No VPM Pickle found.")

                # Process Spikes
                schema = 'kathi' if 'StimulusLabels' in sm else 'izzy'
                
                # We need to aggregate spikes across all trials for a cluster to get a clean PSTH-like trace
                # Latency is usually defined on the aggregated PSTH.
                
                # Structure: cid -> accumulated_baseline, accumulated_response (binned)
                cluster_psth = {} 

                def process_matrix(mat, cid):
                    # mat: (Samples, Trials)
                    if mat.ndim != 2: return
                    rows, cols = mat.shape
                    
                    # Binning
                    # We want to sum across trials first? Yes.
                    # Or sum all spikes in each bin for all trials.
                    
                    # Baseline (-1.0 to 0.0s): 30000 samples -> 1000 bins (1ms)
                    base_slice = mat[WIN_BASE_SAMPLES[0]:WIN_BASE_SAMPLES[1], :]
                    # Sum along trials (axis 1) -> (Samples,)
                    base_trace = np.sum(base_slice, axis=1)
                    # Reshape to (Bins, SamplesPerBin) and sum
                    n_bins_base = base_trace.shape[0] // SAMPLES_PER_BIN
                    base_binned = np.sum(base_trace[:n_bins_base*SAMPLES_PER_BIN].reshape(-1, SAMPLES_PER_BIN), axis=1)
                    
                    # Response (0.0 to 0.1s): 3000 samples -> 100 bins
                    search_slice = mat[WIN_SEARCH_SAMPLES[0]:WIN_SEARCH_SAMPLES[1], :]
                    resp_trace = np.sum(search_slice, axis=1)
                    n_bins_resp = resp_trace.shape[0] // SAMPLES_PER_BIN
                    resp_binned = np.sum(resp_trace[:n_bins_resp*SAMPLES_PER_BIN].reshape(-1, SAMPLES_PER_BIN), axis=1)
                    
                    if cid not in cluster_psth:
                        cluster_psth[cid] = {'base': base_binned, 'resp': resp_binned, 'trials': cols}
                    else:
                        cluster_psth[cid]['base'] += base_binned
                        cluster_psth[cid]['resp'] += resp_binned
                        cluster_psth[cid]['trials'] += cols

                # --- Extraction Logic (Copy from previous script) ---
                if schema == 'izzy':
                    labels_ref = sm['StructureLabels']
                    labels = [_decode_string(labels_ref[i, 0] if labels_ref.ndim > 1 else labels_ref[i], f) for i in range(labels_ref.shape[0])]
                    spike_data = sm['Spikes']
                    for c_idx in range(spike_data.shape[0]):
                        if c_idx not in idx_to_cid: continue
                        cid = idx_to_cid[c_idx]
                        if valid_cids is not None and cid not in valid_cids: continue
                        
                        for b_idx in range(spike_data.shape[1]):
                            label = labels[b_idx].lower() if b_idx < len(labels) else ""
                            if 'rough' in label or 'smooth' in label:
                                ref = spike_data[c_idx, b_idx]
                                try:
                                    mat = f[ref]
                                    process_matrix(mat, cid)
                                except: pass
                                
                elif schema == 'kathi':
                    # ... Copy Kathi logic ...
                    sl_ds = sm['StimulusLabels']
                    found_labels = [] 
                    target_block_idx = -1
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
                            if valid_cids is not None and cid not in valid_cids: continue
                            
                            try:
                                row_ref = spike_mat_ds[c_idx, 0] if spike_mat_ds.ndim > 1 else spike_mat_ds[c_idx]
                                row = f[row_ref]
                                block_ref = row[target_block_idx, 0] if row.ndim > 1 else row[target_block_idx]
                                block = f[block_ref]
                                for s in range(max(block.shape)):
                                    label = found_labels[s].lower() if s < len(found_labels) else ""
                                    if 'rough' in label or 'smooth' in label:
                                        t_ref = block[s, 0] if block.ndim > 1 else block[s]
                                        mat = f[t_ref]
                                        process_matrix(mat, cid)
                            except: pass

                # --- Calculate Latency per Cluster ---
                for cid, data in cluster_psth.items():
                    base = data['base'] # Sum of spikes across all trials
                    resp = data['resp']
                    # Normalize by trials? Not needed for Threshold if Baseline is also summed.
                    # Or better: average per bin (Spikes/Bin).
                    
                    # Baseline Stats
                    mean_base = np.mean(base)
                    std_base = np.std(base)
                    thresh = mean_base + 3 * std_base
                    
                    # Latency Search
                    # Find first index in resp where count > thresh
                    idx = np.where(resp > thresh)[0]
                    if len(idx) > 0:
                        first_lat_ms = idx[0] * BIN_MS # ms
                        latencies.append(first_lat_ms)
                    else:
                        # No response above threshold
                        pass # Treat as NaN or exclude? Exclude for distribution.

        except Exception as e:
            print(f"Error {mouse}: {e}")
            import traceback
            traceback.print_exc()

    return latencies

def plot_histogram(values, color, title, filename):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor(EXT_WHITE)
    ax.set_facecolor(EXT_WHITE)

    if values:
        print(f"DEBUG: {title} - N={len(values)}, Mean={np.mean(values):.2f}, Median={np.median(values):.2f}")

    sns.histplot(values, binwidth=2, binrange=(0, 50), color=color, edgecolor=EXT_WHITE, stat='percent', ax=ax)

    ax.set_xlim(0, 50) # Plot 0-50ms
    ax.set_xlabel("Latency (ms)", fontweight='bold', fontsize=14)
    ax.set_ylabel("Percent of Neurons", fontweight='bold', fontsize=14)
    ax.set_title(title, fontweight='bold', color=EXT_NAVY, fontsize=16)
    
    if len(values) > 0:
        med_val = np.median(values)
        ax.axvline(med_val, color=EXT_NAVY, linestyle='-', linewidth=2, label=f'Median: {med_val:.1f} ms')
        ax.legend()

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"Saved {filename}")

# Run
print("Calculating VPM Latency...")
vpm_lat = calculate_latency(VPM_MICE)
plot_histogram(vpm_lat, EXT_SAGE, "VPM Latency", f"{OUTPUT_DIR}/VPM_Latency_Distribution.png")

print("Calculating POm Latency...")
pom_lat = calculate_latency(POM_MICE)
plot_histogram(pom_lat, EXT_PINK, "POm Latency", f"{OUTPUT_DIR}/POm_Latency_Distribution.png")
