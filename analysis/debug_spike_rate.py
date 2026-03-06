import h5py
import numpy as np

# Use simplified path for kl15 and if31
mice = [{'mouse':'kl15', 'day':1}, {'mouse':'if31', 'day':1}]

for m in mice:
    mouse = m['mouse']
    day = m['day']
    # Best-guess paths
    if mouse == 'if31': path = "/home/izzy/data/if31/day_1/analysis_1/if31_day_1_SpikeMatrices_v7.3.mat"
    else: 
        # Scan Kathi's
        for r in range(1,6):
            p = f"/mnt/multiverse/homes/kathi/data/kl15/day_1/analysis_{r}/kl15_SpikeMatrices.mat"
            import os
            if os.path.exists(p): 
                path = p
                break
    
    if not path:
        print(f"Skipping {mouse}")
        continue

    print(f"Loading {mouse} from {path}...")
    try:
        with h5py.File(path, 'r') as f:
            sm = f['SpikeMatrices']
            # Schema
            schema = 'kathi' if 'StimulusLabels' in sm else 'izzy'
            print(f"  Schema: {schema}")

            # Grab 3 clusters max
            cid_list = []
            if 'ClusterID' in sm:
                cids_ds = sm['ClusterID']
                n_cids = cids_ds.shape[0] if getattr(cids_ds, 'shape', None) else 0
                for i in range(min(n_cids, 3)):
                    try: cid_list.append(int(np.asarray(f[cids_ds[i,0] if cids_ds.ndim>1 else cids_ds[i]]).flatten()[0]))
                    except: pass
            
            print(f"  Clusters: {cid_list}")

            # Grab spikes for first cluster
            if cid_list:
                c_idx = 0 # first one
                cid = cid_list[0]
                
                # Get block index for 'Rough'
                target_block = -1
                if schema == 'kathi':
                    # Simplified block scan
                    sl_ds = sm['StimulusLabels']
                    for b in range(max(sl_ds.shape)):
                        try:
                            # Decode hack
                            s_ref = f[f[sl_ds[b,0]].shape[0][0]] # Skipping decode logic for speed
                            # Just grab any block with spikes?
                            pass
                        except: pass
                    # Actually, use proven logic but minimal
                    print("  Check proven logic output...")

                # Since full logic is slow, let's just inspect SpikeMatrix DIRECTLY for first block
                # Usually Stim/Block 0 is safe
                spike_ds = sm['Spikes'] if 'Spikes' in sm else sm['SpikeMatrix']
                print(f"  SpikeDS shape: {spike_ds.shape}")
                
                # Get trials for first cluster, first block
                try:
                    row_ref = spike_ds[0,0] if spike_ds.ndim>1 else spike_ds[0]
                    trials_ref = f[row_ref] # This is either the trials array (Izzy) or block array (Kathi)

                    # Inspect structure
                    print(f"  Ref shape: {trials_ref.shape}")
                    
                    if schema == 'kathi':
                        # Trials_ref is 'block_row', so we need to pick a block
                        block_ref = trials_ref[0,0] # block 0
                        block = f[block_ref]
                        print(f"  Block 0 shape: {block.shape}")
                        # Pick first stim in block
                        t_ref = block[0,0]
                        spikes = np.array(f[t_ref][:].flatten())
                        print(f"  Spikes (Kathi): {spikes[:5]} (len={len(spikes)})")

                    else:
                        # Izzy: trials_ref is directly the trials (cell array)
                        t_ref = trials_ref[0,0]
                        spikes = np.array(f[t_ref][:].flatten())
                        print(f"  Spikes (Izzy): {spikes[:5]} (len={len(spikes)})")

                except Exception as e:
                    print(f"  Error inspecting spikes: {e}")

    except Exception as e:
        print(f"Error: {e}")
