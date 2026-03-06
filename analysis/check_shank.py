import h5py
import numpy as np

path = "/home/izzy/data/if31/day_1/analysis_1/if31_day_1_SpikeMatrices_v7.3.mat"

with h5py.File(path, 'r') as f:
    sm = f['SpikeMatrices']
    print(f"Keys: {list(sm.keys())}")
    
    # Check for ShankID or Channel
    if 'ShankID' in sm:
        print("Found ShankID dataset!")
        sid = sm['ShankID']
        # Check first few values
        vals = []
        for i in range(min(5, sid.shape[0])):
            ref = sid[i,0] if sid.ndim > 1 else sid[i]
            vals.append(int(np.asarray(f[ref]).flatten()[0]))
        print(f"First 5 ShankIDs: {vals}")
    else:
        print("ShankID dataset NOT found.")
