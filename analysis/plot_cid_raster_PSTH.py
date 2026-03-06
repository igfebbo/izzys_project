import os
import h5py
import numpy as np
import matplotlib.pyplot as plt

# 1. Config
MOUSE = "if31"
DAY = 1
CID = 119
MAT_PATH = f"/mnt/multiverse/homes/izzy/data/{MOUSE}/day_{DAY}/analysis_1/{MOUSE}_day_{DAY}_SpikeMatrices_v7.3.mat"
OUTPUT_PATH = f"/home/izzy/data/results_plots/thalamus/{MOUSE}_cid{CID}_raster.png"

# Poster Aesthetics
EXT_NAVY = '#0E2346'
EXT_WHITE = '#FFFFFF'
EXT_SAGE = '#3D5A5A'  # Darkened Sage
EXT_PINK = '#A64D54'  # Darkened Pink

plt.rcParams.update({
    'font.size': 50,
    'axes.labelsize': 45,
    'axes.titlesize': 45,
    'xtick.labelsize': 45,
    'ytick.labelsize': 45,
})

fs = 30000
t_zeros = 30000
win_sec = (-1.0, 6.0) # Full trial

def _decode_h5_string(obj, f):
    try:
        arr = obj[:]
        flat = np.asarray(arr).flatten()
        if flat.size == 0: return ""
        if np.issubdtype(flat.dtype, np.integer):
            return "".join([chr(int(x)) for x in flat if int(x) != 0]).strip()
        b = b"".join([bytes(x) if isinstance(x, (bytes, bytearray)) else str(x).encode('utf-8') for x in flat])
        return b.decode('utf-8', errors='ignore').strip()
    except Exception: return ""

# 2. Extract Data
with h5py.File(MAT_PATH, 'r') as f:
    sm = f['SpikeMatrices']
    
    # Map CID to index
    cids_ds = sm['ClusterID']
    row_idx = -1
    for i in range(cids_ds.shape[0]):
        ref = cids_ds[i, 0] if cids_ds.ndim > 1 else cids_ds[i]
        if int(np.asarray(f[ref]).flatten()[0]) == CID:
            row_idx = i
            break
            
    if row_idx == -1:
        raise ValueError(f"Cluster {CID} not found in {MAT_PATH}")

    # Find labels block
    sl_ds = sm['StimulusLabels']
    if sl_ds.ndim > 1: sl_ds = f[sl_ds[0,0]] # Deref container if needed
    
    block_idx = -1
    found_labels = []
    for b in range(max(sl_ds.shape)):
        l_ref = sl_ds[b, 0] if sl_ds.ndim > 1 else sl_ds[b]
        l_ds = f[l_ref]
        labels = [_decode_h5_string(f[l_ds[s,0] if l_ds.ndim > 1 else l_ds[s]], f).lower() for s in range(max(l_ds.shape))]
        if any(t in " ".join(labels) for t in ['rough', 'smooth']):
            block_idx = b
            found_labels = labels
            break

    # Get matrices
    spike_mat_ds = sm['SpikeMatrix']
    row_ref = spike_mat_ds[row_idx, 0] if spike_mat_ds.ndim > 1 else spike_mat_ds[row_idx]
    block_ref = f[row_ref][block_idx, 0] if f[row_ref].ndim > 1 else f[row_ref][block_idx]
    block = f[block_ref]
    
    mat_R, mat_S = None, None
    for s in range(max(block.shape)):
        lab = found_labels[s]
        mat = np.array(f[block[s, 0] if block.ndim > 1 else block[s]][:])
        if 'rough' in lab: mat_R = mat
        elif 'smooth' in lab: mat_S = mat

# 3. Plotting
# Determine consistent trial scale
max_trials = max(mat_S.shape[1], mat_R.shape[1])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(30, 20), sharex=True)
fig.patch.set_facecolor(EXT_WHITE)

def plot_raster(ax, mat, title, color, max_t):
    # mat is (Time, Trials)
    n_time, n_trials = mat.shape
    times = (np.arange(n_time) - t_zeros) / fs
    
    for t in range(n_trials):
        spk_idx = np.where(mat[:, t] > 0)[0]
        spk_times = (spk_idx - t_zeros) / fs
        ax.vlines(spk_times, t + 0.5, t + 1.5, color=color, linewidth=4.0)
    
    # Stimulus onset line
    ax.axvline(0, color=EXT_NAVY, linestyle='-', alpha=0.4, linewidth=6)
    
    ax.set_ylabel("Trials", fontweight='bold', fontsize=45)
    ax.set_title(title, fontweight='bold', color=EXT_NAVY, fontsize=50)
    ax.set_facecolor(EXT_WHITE)
    
    # Thicken spines
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_linewidth(5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Tick aesthetics
    ax.tick_params(width=5, length=15)
    
    ax.set_ylim(0, max_t + 2)

plot_raster(ax1, mat_S, "Rough Texture", EXT_PINK, max_trials)
plot_raster(ax2, mat_R, "Smooth Texture", EXT_SAGE, max_trials)


ax2.set_xlabel("Time from stimulus onset (s)", fontweight='bold', fontsize=45)
ax2.set_xlim(win_sec)

#plt.suptitle(f"Neuron: Cluster {CID}", fontweight='bold', fontsize=60, y=0.98, color=EXT_NAVY)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(OUTPUT_PATH, dpi=300)
print(f"Raster saved to {OUTPUT_PATH}")


from scipy.ndimage import gaussian_filter1d

# 1. Config for PSTH
PSTH_OUTPUT_PATH = f"/home/izzy/data/results_plots/thalamus/{MOUSE}_cid{CID}_psth.png"
def get_psth_data(mat, fs):
    if mat is None:
        return None, None, None
        
    # Binning to 50ms as requested
    bin_size_ms = 50.0 
    bins_per_sec = 1000.0 / bin_size_ms
    samples_per_bin = int(fs / bins_per_sec)
    
    # mat is (Samples, Trials)
    n_samples, n_trials = mat.shape
    n_bins = n_samples // samples_per_bin
    
    # Reshape and sum to bin the spikes into 50ms windows
    binned_mat = mat[:n_bins * samples_per_bin, :].reshape(n_bins, samples_per_bin, n_trials).sum(axis=1)
    
    # Convert to Hz: (spikes / bin_duration_sec) 
    # (spikes / bin) * (bins / second)
    hz_mat = binned_mat.astype(np.float64) * bins_per_sec
    
    # Average across trials
    mean_fr = np.mean(hz_mat, axis=1)
    std_fr = np.std(hz_mat, axis=1)
    
    # Also apply a slight smoothing to avoid the "staircase" look if preferred, 
    # but here we'll stick to the raw binned data first to be fast.
    # sigma_bins = 1.0 # 50ms smoothing on 50ms bins is quite aggressive
    # mean_fr = gaussian_filter1d(mean_fr, sigma=sigma_bins)
    # std_fr = gaussian_filter1d(std_fr, sigma=sigma_bins)
    
    # Correct time axis for binned data (centered in the bin)
    t_zeros_bins = t_zeros / samples_per_bin
    times = (np.arange(n_bins) - t_zeros_bins + 0.5) / bins_per_sec
    
    return times, mean_fr, std_fr

# 2. Generate Data
times_R, mean_R, std_R = get_psth_data(mat_R, fs)
times_S, mean_S, std_S = get_psth_data(mat_S, fs)

# 3. Plotting
fig_p, ax = plt.subplots(figsize=(20, 10)) # Adjusted to more reasonable wide aspect
fig_p.patch.set_facecolor(EXT_WHITE)
ax.set_facecolor(EXT_WHITE)

# Plot Rough (Pink)
if times_R is not None:
    ax.plot(times_R, mean_R, color=EXT_SAGE, linewidth=4, label='Smooth Texture')
    ax.fill_between(times_R, mean_R - (std_R/2), mean_R + (std_R/2), color=EXT_SAGE, alpha=0.2, edgecolor='none')

# Plot Smooth (Sage)
if times_S is not None:
    ax.plot(times_S, mean_S, color=EXT_PINK, linewidth=4, label='Rough Texture')
    ax.fill_between(times_S, mean_S - (std_S/2), mean_S + (std_S/2), color=EXT_PINK, alpha=0.2, edgecolor='none')

# Aesthetics
ax.axvline(0, color=EXT_NAVY, linestyle='-', alpha=0.3, linewidth=3)
ax.set_xlabel("Time from stimulus onset (s)", fontweight='bold', fontsize=30)
ax.set_ylabel("Firing Rate (Hz)", fontweight='bold', fontsize=30)
ax.set_xlim(win_sec)
ax.set_ylim(bottom=0) 

# Legend & Spines
ax.legend(frameon=True, loc='upper right', fontsize=25, facecolor='white', edgecolor=EXT_NAVY)
for spine in ['left', 'bottom']:
    ax.spines[spine].set_linewidth(3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(width=3, length=10, labelsize=20)

#plt.title(f"PSTH: Cluster {CID} (Mean ± SEM)", fontweight='bold', fontsize=35, color=EXT_NAVY, pad=20)
plt.tight_layout()
plt.savefig(PSTH_OUTPUT_PATH, dpi=300)
print(f"PSTH saved to {PSTH_OUTPUT_PATH}")