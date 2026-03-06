import scipy.io
import numpy as np

MAT_PATH = "/home/izzy/data/if31/day_1/analysis_1/if31_day_1_rateTables_v7.mat"
data = scipy.io.loadmat(MAT_PATH)
rt = data['rateTables']
cluster = rt[0, 43]
rt_field = cluster['RateTable']

print(f"rt_field shape: {rt_field.shape}")
block0 = rt_field[0, 0]
print(f"block0 type: {type(block0)}")
print(f"block0 shape: {block0.shape}")

# If block0 is (1, 2)
stim0 = block0[0, 0]
print(f"stim0 type: {type(stim0)}")
if hasattr(stim0, 'dtype'):
    print(f"stim0 dtype: {stim0.dtype}")
    print(f"stim0 fields: {stim0.dtype.names}")

# Try to see if it's a nested array
if isinstance(stim0, np.ndarray) and stim0.dtype.kind == 'O':
    print("stim0 is an object array, unwrapping...")
    inner = stim0.item()
    print(f"inner type: {type(inner)}")
    if hasattr(inner, 'dtype'):
        print(f"inner fields: {inner.dtype.names}")
