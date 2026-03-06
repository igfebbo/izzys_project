import h5py
import numpy as np

MAT_PATH = "/home/izzy/data/if46/day_2/analysis_1/if46_day_2_rateTables.mat"
CID = 182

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

with h5py.File(MAT_PATH, 'r') as f:
    rt = f['rateTables']
    cids = rt['ClusterID']
    row_idx = -1
    for i in range(cids.shape[0]):
        ref = cids[i, 0]
        if int(np.asarray(f[ref]).flatten()[0]) == CID:
            row_idx = i
            break
            
    if row_idx == -1:
        print(f"CID {CID} not found")
        exit()

    print(f"Found CID {CID} at row {row_idx}")
    
    sl_ds = rt['StimulusLabels']
    row_sl_ref = sl_ds[row_idx, 0]
    row_sl = f[row_sl_ref]
    
    n_blocks = max(row_sl.shape)
    print(f"Number of blocks: {n_blocks}")
    
    rate_table_ds = rt['RateTable']
    row_rt_ref = rate_table_ds[row_idx, 0]
    row_rt = f[row_rt_ref]
    
    for b in range(n_blocks):
        l_ref = row_sl[b, 0]
        l_ds = f[l_ref]
        labels = []
        for s in range(max(l_ds.shape)):
            s_ref = l_ds[s, 0]
            labels.append(_decode_h5_string(f[s_ref], f).lower())
        
        print(f"Block {b} labels: {labels}")
        
        rt_ref = row_rt[b, 0]
        rt_obj = f[rt_ref]
        # rt_obj is likely a cell array (1, n_stims)
        print(f"  Block {b} RateTable shape: {rt_obj.shape}")
        
        for s in range(max(rt_obj.shape)):
            s_data_ref = rt_obj[s, 0] if rt_obj.ndim > 1 else rt_obj[s]
            s_data = np.array(f[s_data_ref][:]).flatten()
            print(f"    Stim {s} ({labels[s] if s < len(labels) else '??'}): length={len(s_data)}, sum={np.sum(s_data):.2f}, max={np.max(s_data):.2f}")
