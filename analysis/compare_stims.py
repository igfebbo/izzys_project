import h5py
import numpy as np

# Path to if31 (VPM)
path = "/home/izzy/data/if31/day_1/analysis_1/if31_day_1_SpikeMatrices_v7.3.mat"

print(f"Inspecting {path}...")

with h5py.File(path, 'r') as f:
    sm = f['SpikeMatrices']
    
    # Grab a cluster (e.g. idx 0)
    spike_ds = sm['Spikes'] if 'Spikes' in sm else sm['SpikeMatrix']
    
    # Block 0
    row_ref = spike_ds[0,0] # Cluster 0
    trials_ref = f[row_ref] 
    
    # Access Block/Trial structure
    # For VPM (Izzy schema), trials_ref IS the block of trials? 
    # Or is it (n_blocks, 1)?
    print(f"Ref structure shape: {trials_ref.shape}")
    
    # Let's look at the first block (index 0)
    # usually trials_ref is (n_blocks, 1) or (1, n_blocks)
    
    if trials_ref.shape[1] > 1:
        # It's likely (1, n_blocks)
        b_ref = trials_ref[0, 0]
    else:
        b_ref = trials_ref[0, 0]
        
    block = f[b_ref]
    print(f"Block 0 shape: {block.shape}")
    
    # If block has multiple stimuli (e.g. 2), let's compare them
    if max(block.shape) >= 2:
        t0_ref = block[0,0]
        t1_ref = block[1,0] if block.ndim > 1 else block[1]
        
        s0 = np.array(f[t0_ref][:].flatten())
        s1 = np.array(f[t1_ref][:].flatten())
        
        print(f"Sum Stim 0: {np.sum(s0)}")
        print(f"Sum Stim 1: {np.sum(s1)}")
        
        if np.array_equal(s0, s1):
            print("WARNING: Stim 0 and Stim 1 are IDENTICAL.")
        else:
            print("SUCCESS: Stim 0 and Stim 1 are DIFFERENT.")
            print(f"Length Stim 0: {len(s0)}")
            print(f"Length Stim 1: {len(s1)}")
