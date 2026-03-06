import h5py
import numpy as np

# Test "Decreasing Rate" Filter
# Calculate Mean Rate in First 1/3 vs Last 1/3 of trials.
# If Ratio (First/Last) > Threshold, mark as Unstable/Lost.

target_configs = [
    {'mouse': 'if47', 'day': '1', 'cid': 69, 'name': 'c69 (Artifact/Lost)'},
    {'mouse': 'if44', 'day': '1', 'cid': 74, 'name': 'c74 (Late/Found)'},
    {'mouse': 'if46', 'day': '2', 'cid': 68, 'name': 'c68 (Stable Good)'}
]

for cfg in target_configs:
    path = f"/mnt/multiverse/homes/izzy/data/{cfg['mouse']}/day_{cfg['day']}/analysis_1/{cfg['mouse']}_day_{cfg['day']}_SpikeMatrices.mat"
    try:
        with h5py.File(path, 'r') as f:
            sm = f['SpikeMatrices']
            cids_ds = sm['ClusterID']
            idx = -1
            for i in range(cids_ds.shape[0]):
                ref = cids_ds[i, 0]
                try: 
                    if int(f[ref][0,0]) == cfg['cid']: idx = i
                except: pass
            
            if idx == -1: 
                print(f"{cfg['name']} not found")
                continue
            
            spike_mat_ds = sm['SpikeMatrix']
            c_ref = spike_mat_ds[idx, 0]
            block_data = f[f[c_ref][0, 0]]
            
            # Combine all trials
            all_counts = []
            for s in range(max(block_data.shape)):
                s_mat = f[block_data[s, 0]][:]
                # s_mat (Time, Trials)
                # Count per trial
                counts = np.sum(s_mat[60000:180000, :], axis=0) # Response window
                all_counts.extend(counts)
            
            all_counts = np.array(all_counts)
            n_total = len(all_counts)
            n_third = n_total // 3
            
            part1 = all_counts[:n_third]
            part3 = all_counts[-n_third:]
            
            mean1 = np.mean(part1) / 4.0 # Hz (4s window)
            mean3 = np.mean(part3) / 4.0
            
            epsilon = 0.1
            ratio = mean1 / (mean3 + epsilon)
            
            print(f"\n--- {cfg['name']} ---")
            print(f"  First 1/3 Mean: {mean1:.2f} Hz")
            print(f"  Last 1/3 Mean: {mean3:.2f} Hz")
            print(f"  Ratio (First/Last): {ratio:.2f}")
            
            if ratio > 5.0:
                print("  -> EXCLUDE (Unstable Decreasing)")
            else:
                print("  -> KEEP (Stable or Increasing)")
                
    except Exception as e:
        print(e)
