import h5py
import numpy as np
import sys

mat_path = '/mnt/multiverse/homes/izzy/data/if44/day_1/analysis_1/if44_day_1_SpikeMatrices.mat'

def print_structure(name, obj):
    print(f"{name}: {type(obj)}")

try:
    print(f"Attempting to load {mat_path} with h5py...")
    
    with h5py.File(mat_path, 'r') as f:
        print("Loaded with h5py")
        print(f"Root keys: {list(f.keys())}")
        
        if 'SpikeMatrices' in f:
            sm = f['SpikeMatrices']
            print(f"SpikeMatrices type: {type(sm)}")
            if hasattr(sm, 'shape'):
                print(f"SpikeMatrices shape: {sm.shape}")
                
            if isinstance(sm, h5py.Group):
                print(f"SpikeMatrices Keys (Fields): {list(sm.keys())}")
                
                # Try to read ClusterIDs
                if 'ClusterID' in sm:
                    cid_ds = sm['ClusterID']
                    print(f"ClusterID dataset shape: {cid_ds.shape}")
                    # In v7.3, data is often transposed. 
                    # If it's a numeric array, we can read directly.
                    # If it's cell array, it's refs.
                    try:
                        cids = cid_ds[:]
                        print(f"ClusterIDs sample: {cids.flatten()[:5]}")
                    except Exception as e:
                        print(f"Could not read ClusterIDs directly: {e}")
                
                # Inspect StimulusLabels to find the right block
                block_idx = -1
                if 'StimulusLabels' in sm:
                    sl_ref_ds = sm['StimulusLabels']
                    # sl_ref_ds is (46, 1) - one per cluster
                    
                    try:
                        # Get ref for Cluster 0
                        c0_sl_ref = sl_ref_ds[0, 0]
                        c0_sl_ds = f[c0_sl_ref] # This is likely (1, 9) or (9, 1)
                        print(f"Cluster 0 StimulusLabels shape: {c0_sl_ds.shape}")
                        
                        # Iterate through blocks in c0_sl_ds
                        # (Assuming shape is something like (N_blocks, 1) or (1, N_blocks))
                        
                        n_blocks = max(c0_sl_ds.shape)
                        
                        for b in range(n_blocks):
                            try:
                                # Access ref for this block
                                block_label_ref = c0_sl_ds[0, b] if c0_sl_ds.shape[0]==1 else c0_sl_ds[b, 0]
                                
                                # This ref points to a cell array of labels for that block (e.g. Rough, Smooth)
                                # OR it points directly to the label string?
                                # In rateTables it was Block -> [Label1, Label2]
                                
                                block_labels_obj = f[block_label_ref]
                                
                                # Check if this obj is a dataset of refs (Cell array of strings)
                                # or direct string/char array
                                
                                labels_in_block = []
                                
                                if block_labels_obj.dtype == 'object': # Cell array of strings
                                    n_stims = max(block_labels_obj.shape)
                                    for s in range(n_stims):
                                        s_ref = block_labels_obj[0, s] if block_labels_obj.shape[0]==1 else block_labels_obj[s, 0]
                                        s_obj = f[s_ref]
                                        s_str = "".join([chr(x) for x in s_obj[:].flatten()])
                                        labels_in_block.append(s_str)
                                else:
                                    # Maybe it IS the string (if just 1 label?)
                                    s_str = "".join([chr(x) for x in block_labels_obj[:].flatten()])
                                    labels_in_block.append(s_str)
                                    
                                print(f"Block {b} Labels: {labels_in_block}")
                                
                                # Check if this is the Rough/Smooth block
                                if any('rough' in l.lower() or 'smooth' in l.lower() for l in labels_in_block):
                                    block_idx = b
                                    print(f"-> Found relevant block at index {b}")
                                    break
                                    
                            except Exception as e2:
                                print(f"Error reading block {b}: {e2}")

                    except Exception as e:
                        print(f"Error accessing Cluster 0 labels: {e}")

                if block_idx != -1 and 'SpikeMatrix' in sm:
                    print(f"\nInspecting SpikeMatrix Block {block_idx} for Cluster 0")
                    sm_ds = sm['SpikeMatrix'] # (46, 1) refs
                    c0_ref = sm_ds[0, 0]
                    c0_blocks_ds = f[c0_ref] # (1, 9) refs
                    
                    # Get the specific block
                    block_data_ref = c0_blocks_ds[0, block_idx]
                    block_data = f[block_data_ref]
                    print(f"Block Data Type: {type(block_data)}, Shape: {block_data.shape}")
                    
                    # Inspect contents of this block (likely N_stim x 1)
                    # For Rough/Smooth exp, we expect 2 stimuli (Smooth, Rough)
                    if block_data.shape[1] >= 1:
                        stim0_ref = block_data[0, 0] # First stimulus (Smooth?)
                        stim0_data = f[stim0_ref]
                        print(f"Stimulus 0 Data Shape: {stim0_data.shape}")
                        
                        # Is this a matrix? (N_trials x Time)? Or Cell array of trials?
                        # Or just a list of spike times?
                        # If it is sparse (Trials x Time), we can count trials = N_trials
                        
                        # Check distinct values if possible to see if it's times
                        try:
                             sample = stim0_data[:5, :5] if stim0_data.ndim > 1 else stim0_data[:5]
                             print(f"Sample data: {sample}")
                        except: pass
                        
                        count_trials = stim0_data.shape[0] if stim0_data.ndim > 0 else 0
                        print(f"Cluster 0, Stim 0 Trial Count (cols): {stim0_data.shape[1] if stim0_data.ndim > 1 else 1}")

                    # Check another cluster (e.g. Cluster 5) to see if trial count varies
                    if sm_ds.shape[0] > 5:
                        c5_ref = sm_ds[5, 0]
                        c5_blocks_ds = f[c5_ref]
                        block_data_ref = c5_blocks_ds[0, block_idx]
                        block_data = f[block_data_ref]
                        if block_data.shape[1] >= 1:
                            stim0_ref = block_data[0, 0]
                            stim0_data = f[stim0_ref]
                            # Assuming Shape is (Time, Trials) based on previous [210001, 103]
                            print(f"Cluster 5, Stim 0 Data Shape: {stim0_data.shape}")
                            
                    # Check Last Cluster
                    last_idx = sm_ds.shape[0] - 1
                    cLast_ref = sm_ds[last_idx, 0]
                    cLast_blocks_ds = f[cLast_ref]
                    block_data_ref = cLast_blocks_ds[0, block_idx]
                    block_data = f[block_data_ref]
                    if block_data.shape[1] >= 1:
                         stim0_ref = block_data[0, 0]
                         stim0_data = f[stim0_ref]
                         print(f"Cluster {last_idx}, Stim 0 Data Shape: {stim0_data.shape}")

except Exception as e:
    print(f"Error: {e}")
