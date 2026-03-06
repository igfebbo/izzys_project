import h5py
import numpy as np

MAT_PATH = "/home/izzy/data/if31/day_1/analysis_1/if31_day_1_rateTables_v7.3.mat"
with h5py.File(MAT_PATH, 'r') as f:
    rt = f['rateTables']
    # Cluster 43 is CID 119
    rt_ref = rt['RateTable'][43, 0]
    block_cells = f[rt_ref]
    b0_ref = block_cells[0, 0]
    stim_cells = f[b0_ref]
    smooth_ref = stim_cells[0, 0]
    obj = f[smooth_ref]
    
    print(f"Object type: {type(obj)}")
    if isinstance(obj, h5py.Group):
        print(f"Group keys: {list(obj.keys())}")
        for k in obj.keys():
            print(f"  Field {k} type: {type(obj[k])}")
            if isinstance(obj[k], h5py.Dataset):
                print(f"    shape: {obj[k].shape}, dtype: {obj[k].dtype}")
    elif isinstance(obj, h5py.Dataset):
        print(f"Dataset dtype: {obj.dtype}")
        print(f"Dataset shape: {obj.shape}")
