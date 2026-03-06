import os
import pickle
import h5py
import numpy as np
import sys

# Paths from the original script
MICE = [
    dict(mouse="if31", day=1),
    dict(mouse="if33", day=1),
]

def get_hdf5_container(dataset, file_handle):
    try:
        ref = dataset[0,0] if getattr(dataset,'ndim',0)>1 else dataset[0]
        return file_handle[ref]
    except Exception:
        return dataset

def _decode_h5_string(obj, f):
    try:
        arr = obj[:]
        flat = np.asarray(arr).flatten()
        if flat.size == 0: return ""
        if np.issubdtype(flat.dtype, np.integer):
            return "".join([chr(int(x)) for x in flat if int(x) != 0]).strip()
        try:
            b = b"".join([bytes(x) if isinstance(x, (bytes, bytearray)) else str(x).encode('utf-8') for x in flat])
            return b.decode('utf-8', errors='ignore').strip()
        except:
            return " ".join([str(x) for x in flat]).strip()
    except:
        return ""

def main():
    for m in MICE:
        mouse = m['mouse']
        day = m['day']
        
        pkl_path = f"/home/izzy/data/{mouse}/day_{day}/analysis_1/{mouse}_TSI_full_trial.pkl"
        mat_path = f"/home/izzy/data/{mouse}/day_{day}/analysis_1/{mouse}_day_{day}_SpikeMatrices_v7.3.mat"
        if not os.path.exists(mat_path):
             mat_path = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_{day}/analysis_1/{mouse}_day_{day}_SpikeMatrices_v7.3.mat"

        print(f"\n--- Analyzing {mouse} ---")
        
        # 1. Identity Bad units from PKL
        if not os.path.exists(pkl_path):
            print(f"PKL not found: {pkl_path}")
            continue
            
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
            
        bad_cids = []
        for cid, info in data['cluster_data'].items():
            if info.get('bin_tsi_details'):
                for b in info['bin_tsi_details']:
                    # Baseline bins are 0,1,2,3,4 (< 0s)
                    if b['bin_idx'] < 5 and b.get('is_selective'):
                        bad_cids.append(cid)
                        break # Count once per unit
        
        print(f"Found {len(bad_cids)} units with baseline selectivity: {bad_cids}")
        
        if not bad_cids:
            continue
            
        # 2. Load Mat Data for these units
        with h5py.File(mat_path, 'r') as f:
            sm = f['SpikeMatrices']
            
            # Map CIDs
            idx_to_cid = {}
            cids_ds = sm['ClusterID']
            n_cids = cids_ds.shape[0] if getattr(cids_ds, 'shape', None) else 0
            cid_to_idx = {}
            
            for i in range(n_cids):
                try:
                    ref = cids_ds[i, 0] if getattr(cids_ds, 'ndim', 0) > 1 else cids_ds[i]
                    obj = f[ref]
                    val = int(np.asarray(obj).flatten()[0])
                    idx_to_cid[i] = val
                    cid_to_idx[val] = i
                except: continue
                
            # Find Block
            sl_ds = get_hdf5_container(sm['StimulusLabels'], f)
            n_blocks = max(sl_ds.shape)
            block_idx = -1
            found_labels = []
            
            for b in range(n_blocks):
                try:
                    l_ref = sl_ds[b,0] if getattr(sl_ds,'ndim',0)>1 else sl_ds[b]
                    l_ds = f[l_ref]
                    labels = []
                    n_stims = max(l_ds.shape)
                    for s in range(n_stims):
                        s_ref = l_ds[s,0] if getattr(l_ds,'ndim',0)>1 else l_ds[s]
                        labels.append(_decode_h5_string(f[s_ref], f).lower())
                    
                    joined = " ".join(labels)
                    if any(t in joined for t in ['rough', 'smooth']):
                        block_idx = b
                        found_labels = labels
                        break
                except: continue
            
            if block_idx == -1:
                print("Block not found")
                continue
                
            # Extract Data
            spike_mat_ds = sm['SpikeMatrix']
            t_zeros = 30000
            fs = 30000
            
            print(f"{'CID':<10} {'BaseHz':<10} {'TotalSpikes(Base)':<20} {'#TrialsWithSpikes':<20}")
            print("-" * 60)
            
            for cid in bad_cids:
                if cid not in cid_to_idx:
                    print(f"{cid:<10} Not Found in Mat")
                    continue
                    
                i = cid_to_idx[cid]
                row_ref = spike_mat_ds[i, 0] if spike_mat_ds.ndim > 1 else spike_mat_ds[i]
                row = f[row_ref]
                block_ref = row[block_idx, 0] if row.ndim > 1 else row[block_idx]
                block = f[block_ref]
                
                # Load all trials for Rough/Smooth
                all_spikes = []
                n_stims = max(block.shape)
                for s in range(n_stims):
                    label = found_labels[s].lower() if s < len(found_labels) else ""
                    if 'rough' in label or 'smooth' in label:
                        s_ref = block[s, 0] if block.ndim > 1 else block[s]
                        mat = np.array(f[s_ref][:])
                        all_spikes.append(mat)
                
                if not all_spikes:
                    print(f"{cid:<10} No Data")
                    continue
                    
                # Concatenate trials (Time x Trials)
                # Note: They might differ in trial count, so we process list
                total_base_spikes = 0
                total_trials = 0
                nonzero_trials = 0
                
                # Baseline is -1.0s to 0.0s relative to t_zeros
                # t_zeros = 30000. Start = 0. End = 30000.
                s_samp = 0
                e_samp = 30000
                
                trials_base_rates = []
                
                for mat in all_spikes:
                    # mat is (Time x Trials)
                    if mat.shape[0] < e_samp: continue
                    
                    base_chunk = mat[s_samp:e_samp, :]
                    spike_counts = base_chunk.sum(axis=0)
                    
                    total_base_spikes += spike_counts.sum()
                    total_trials += len(spike_counts)
                    nonzero_trials += (spike_counts > 0).sum()
                    trials_base_rates.extend(spike_counts / 1.0) # 1 sec dur
                    
                mean_hz = np.mean(trials_base_rates) if trials_base_rates else 0
                
                print(f"{cid:<10} {mean_hz:<10.4f} {total_base_spikes:<20} {nonzero_trials}/{total_trials}")

if __name__ == "__main__":
    main()
