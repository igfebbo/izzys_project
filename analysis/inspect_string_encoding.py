import h5py
import numpy as np

# Use confirmed path for kl15
path = None
mouse = 'kl15'
day = 1
for rec in range(1, 6):
    p = f"/mnt/multiverse/homes/kathi/data/{mouse}/day_{day}/analysis_{rec}/{mouse}_SpikeMatrices.mat"
    import os
    if os.path.exists(p):
        path = p
        break

if not path:
    print("File not found")
    exit()

print(f"Inspecting {path}")
with h5py.File(path, 'r') as f:
    sm = f['SpikeMatrices']
    sl = sm['StimulusLabels']
    
    # Inspect first block
    b_ref = sl[0,0] if sl.ndim > 1 else sl[0]
    b = f[b_ref]
    print(f"Block 0: Shape {b.shape}, Dtype {b.dtype}")
    
    # Inspect first stimulus in first block
    s_ref = b[0,0] if b.ndim > 1 else b[0]
    s_obj = f[s_ref]
    print(f"Stim 0 Obj: Shape {s_obj.shape}, Dtype {s_obj.dtype}")
    
    raw_vals = s_obj[:]
    print(f"Raw Values: {raw_vals}")
    print(f"Flattened: {raw_vals.flatten()}")
    
    # Try decoding
    try:
        decoded = "".join(chr(c) for c in raw_vals.flatten())
        print(f"Decoded: '{decoded}'")
    except Exception as e:
        print(f"Decoding error: {e}")
