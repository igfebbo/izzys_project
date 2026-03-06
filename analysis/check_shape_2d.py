import h5py
import numpy as np

path = "/mnt/multiverse/homes/kathi/data/kl15/day_1/analysis_1/kl15_SpikeMatrices.mat"

with h5py.File(path, 'r') as f:
    sm = f['SpikeMatrices']
    spike_ds = sm['Spikes'] if 'Spikes' in sm else sm['SpikeMatrix']
    
    # Block 0 (Kathi schema: spike_ds -> row -> block -> stim -> matrix)
    row_ref = spike_ds[0,0]
    row = f[row_ref]
    block_ref = row[0,0] # Block 0
    block = f[block_ref]
    
    # Stim 0
    s_ref = block[0,0]
    s_mat = f[s_ref]
    
    print(f"Stim 0 Matrix Shape: {s_mat.shape}")
    print(f"Stim 0 Matrix Dtype: {s_mat.dtype}")
