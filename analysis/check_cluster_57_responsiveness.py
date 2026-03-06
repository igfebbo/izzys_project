import os
import h5py
import numpy as np
import sys

# Paths
mouse = "if31"
day = 1
mat_path = f"/home/izzy/data/{mouse}/day_{day}/analysis_1/{mouse}_day_{day}_SpikeMatrices_v7.3.mat"
if not os.path.exists(mat_path):
     mat_path = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_{day}/analysis_1/{mouse}_day_{day}_SpikeMatrices_v7.3.mat"

# Add project root to path for metrics import
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from spike_pipeline.metrics import compute_responsiveness_binned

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

def get_hdf5_container(dataset, file_handle):
    try:
        ref = dataset[0,0] if getattr(dataset,'ndim',0)>1 else dataset[0]
        return file_handle[ref]
    except Exception:
        return dataset

def main():
    target_cid = 57
    print(f"--- Checking Responsiveness for CID {target_cid} ({mouse}) ---")
    
    with h5py.File(mat_path, 'r') as f:
        sm = f['SpikeMatrices']
        idx_to_cid = {}
        cids_ds = sm['ClusterID']
        n_cids = cids_ds.shape[0] if getattr(cids_ds, 'shape', None) else 0
        target_idx = -1
        
        for i in range(n_cids):
            try:
                ref = cids_ds[i, 0] if getattr(cids_ds, 'ndim', 0) > 1 else cids_ds[i]
                obj = f[ref]
                val_arr = np.asarray(obj).flatten()
                if val_arr.size > 0 and int(val_arr[0]) == target_cid:
                    target_idx = i
                    break
            except: continue
        
        if target_idx == -1:
            print(f"Cluster {target_cid} not found.")
            return

        # Find Stimulus Block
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

        # Extract Data
        spike_mat_ds = sm['SpikeMatrix']
        row_ref = spike_mat_ds[target_idx, 0] if spike_mat_ds.ndim > 1 else spike_mat_ds[target_idx]
        row = f[row_ref]
        block_ref = row[block_idx, 0] if row.ndim > 1 else row[block_idx]
        block = f[block_ref]
        
        fs = 30000
        t_zeros = 30000
        analysis_win = (-1.0, 6.0)
        
        for texture in ['Rough', 'Smooth']:
            mat = None
            n_stims = max(block.shape)
            for s in range(n_stims):
                label = found_labels[s].lower() if s < len(found_labels) else ""
                if texture.lower() in label:
                    s_ref = block[s, 0] if block.ndim > 1 else block[s]
                    mat = np.array(f[s_ref][:])
                    break
            
            if mat is None:
                print(f"{texture}: No data found.")
                continue
                
            # Compute Baseline
            base_rate = mat[t_zeros - fs : t_zeros, :].sum(axis=0) / 1.0
            
            # Run Test (Using alpha=0.01 as we discussed, or 0.05? 
            # The current script on disk is using 0.05 I believe, I haven't changed it yet.
            # I will use 0.05 to match current results).
            is_resp, diag = compute_responsiveness_binned(
                mat, 
                baseline_rate=base_rate, 
                t_zeros=t_zeros, 
                resp_win=analysis_win,
                alpha=0.05 
            )
            
            print(f"\n{texture} Responsiveness:")
            print(f"  Significant Bins (Indices): {diag['sig_bin_indices']}")
            
            # Print times
            if diag['sig_bin_indices']:
                times = [ -1000 + (b * 200) for b in diag['sig_bin_indices']]
                print(f"  Significant Times (ms): {times}")
            else:
                print("  No significant bins.")

if __name__ == "__main__":
    main()
