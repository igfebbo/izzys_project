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

def calculate_firing_rates(mice_list):
    rates = []
    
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
                            val = np.asarray(f[ref]).flatten()[0]
                            idx_to_cid[i] = int(val)
                        except: pass

                # Schema & Extraction
                schema = 'kathi' if 'StimulusLabels' in sm else 'izzy'
                cluster_spikes = {} 
                
                if schema == 'izzy':
                    labels_ref = sm['StructureLabels']
                    labels = [_decode_string(labels_ref[i, 0] if labels_ref.ndim > 1 else labels_ref[i], f) for i in range(labels_ref.shape[0])]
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
                                    cluster_spikes[cid].append(np.array(f[t_ref][:].flatten()))

                elif schema == 'kathi':
                    sl_ds = sm['StimulusLabels']
                    n_blocks = max(sl_ds.shape) if hasattr(sl_ds, 'shape') else 0
                    target_block_idx = -1
                    found_labels = [] 
                    for b in range(n_blocks):
                        try:
                            l_ref = sl_ds[b,0] if getattr(sl_ds,'ndim',0)>1 else sl_ds[b]
                            l_ds = f[l_ref]
                            block_labels = []
                            n_stims = max(l_ds.shape)
                            for s in range(n_stims):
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
                                        cluster_spikes[cid].append(np.array(f[t_ref][:].flatten()))
                            except: pass

                # Calculate Rate (Hz)
                # Assuming window is roughly 0 to end of spikes, or just simple Count / Duration
                # We saw range 0.00 to 1.00. We will assume 1s duration.
                for cid, trials in cluster_spikes.items():
                    if not trials: continue
                    total_spikes = sum(len(t) for t in trials)
                    total_time = len(trials) * 1.0 # Assuming 1.0s per trial based on debug
                    
                    if total_time > 0:
                        rates.append(total_spikes / total_time)
                        
        except Exception as e:
            print(f"Error {mouse}: {e}")
            
    return rates

def plot_histogram(values, color, title, filename):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor(EXT_WHITE)
    ax.set_facecolor(EXT_WHITE)

    # Log scale might be better if range is huge, but linear is standard
    # Let's cap at 50Hz for display if needed
    sns.histplot(values, binwidth=2, binrange=(0, 60), color=color, edgecolor=EXT_WHITE, stat='percent', ax=ax)

    ax.set_xlim(0, 60)
    # No fixed Y limit, let it scale
    ax.set_xlabel("Firing Rate during Texture (Hz)", fontweight='bold', fontsize=14)
    ax.set_ylabel("Percent of Neurons", fontweight='bold', fontsize=14)
    ax.set_title(title, fontweight='bold', color=EXT_NAVY, fontsize=16)
    
    if values:
        mean_val = np.mean(values)
        ax.axvline(mean_val, color=EXT_NAVY, linestyle='--', linewidth=2, label=f'Mean: {mean_val:.1f} Hz')
        ax.legend()

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"Saved {filename}")

print("Calculating VPM Rates...")
vpm_rates = calculate_firing_rates(VPM_MICE)
plot_histogram(vpm_rates, EXT_SAGE, "VPM Responsiveness", f"{OUTPUT_DIR}/VPM_Rate_Distribution.png")

print("Calculating POm Rates...")
pom_rates = calculate_firing_rates(POM_MICE)
plot_histogram(pom_rates, EXT_PINK, "POm Responsiveness", f"{OUTPUT_DIR}/POm_Rate_Distribution.png")
