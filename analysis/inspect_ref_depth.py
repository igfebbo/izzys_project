import h5py

path = "/mnt/multiverse/homes/kathi/data/kl15/day_1/analysis_1/kl15_SpikeMatrices.mat"

with h5py.File(path, 'r') as f:
    sm = f['SpikeMatrices']
    sl = sm['StimulusLabels']
    
    # Block 0
    b_ref = sl[0,0]
    b = f[b_ref] # (1,1) object
    
    # Stim 0 (which is apparently an array of refs?)
    s_ref = b[0,0]
    s_obj = f[s_ref] # (2,1) object
    print(f"s_obj shape: {s_obj.shape}")
    
    # Let's inspect what these 2 refs point to
    ref1 = s_obj[0,0]
    ref2 = s_obj[1,0]
    
    obj1 = f[ref1]
    obj2 = f[ref2]
    
    print(f"Obj1: {obj1}, Shape {obj1.shape}, Dtype {obj1.dtype}")
    print(f"Obj2: {obj2}, Shape {obj2.shape}, Dtype {obj2.dtype}")
    
    # Try converting to chars
    try:
        str1 = "".join(chr(c) for c in obj1[:].flatten())
        print(f"Str1: '{str1}'")
    except: pass
    
    try:
        str2 = "".join(chr(c) for c in obj2[:].flatten())
        print(f"Str2: '{str2}'")
    except: pass
