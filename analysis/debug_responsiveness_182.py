import os
import h5py
import numpy as np
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from spike_pipeline.metrics import compute_responsiveness_binned

MOUSE = "if46"
DAY = 2
CID = 182
MAT_PATH = f"/home/izzy/data/{MOUSE}/day_{DAY}/analysis_1/{MOUSE}_day_{DAY}_SpikeMatrices.mat"

fs = 30000
t_zeros = 30000
analysis_win = (-1.0, 6.0)

with h5py.File(MAT_PATH, 'r') as f:
    sm = f['SpikeMatrices']
    cids_ds = sm['ClusterID']
    idx = -1
    for i in range(cids_ds.shape[0]):
        ref = cids_ds[i, 0]
        if int(np.asarray(f[ref]).flatten()[0]) == CID:
            idx = i
            break
    
    spike_mat_ds = sm['SpikeMatrix']
    row_ref = spike_mat_ds[idx, 0]
    row = f[row_ref]
    block_ref = row[0, 0] # Assuming block 0
    block = f[block_ref]
    
    mat_R = np.array(f[block[1, 0]][:]) # Block 0, stim 1 is rough
    mat_S = np.array(f[block[0, 0]][:]) # Block 0, stim 0 is smooth

    for mat, label in [(mat_R, 'Rough'), (mat_S, 'Smooth')]:
        base_rate = mat[t_zeros - fs : t_zeros, :].sum(axis=0) / 1.0
        is_resp, diag = compute_responsiveness_binned(mat, baseline_rate=base_rate, t_zeros=t_zeros, resp_win=analysis_win, alpha=0.01)
        print(f"{label} Responsive Bins: {sorted(list(diag['sig_bin_indices']))}")
