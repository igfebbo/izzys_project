import h5py
import numpy as np

MAT_PATH = "/home/izzy/data/if31/day_1/analysis_1/if31_day_1_rateTables_v7.3.mat"
with h5py.File(MAT_PATH, 'r') as f:
    rt = f['rateTables']
    rt_ref = rt['RateTable'][43, 0]
    block_cells = f[rt_ref]
    b0_ref = block_cells[0, 0]
    stim_cells = f[b0_ref]
    smooth_ref = stim_cells[0, 0]
    obj = f[smooth_ref]
    
    print(f"Attrs: {list(obj.attrs.keys())}")
    for k in obj.attrs.keys():
        print(f"  {k}: {obj.attrs[k]}")
    
    # Check if there is a 'data' dataset or something similar in the same group?
    # Wait, smooth_ref is a reference to a dataset. Is it in a group that has other things?
    # We can't easily find 'parent group' from Dataset in h5py if it's referenced?
    # Actually Dataset.name gives the path.
    print(f"Dataset path: {obj.name}")
    parent = obj.parent
    print(f"Parent keys: {list(parent.keys())}")
