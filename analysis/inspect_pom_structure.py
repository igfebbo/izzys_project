import h5py
import os

# POm path logic
file_path = None
mouse = 'kl15'
day = 1
for rec in range(1, 6):
    p = f"/mnt/multiverse/homes/kathi/data/{mouse}/day_{day}/analysis_{rec}/{mouse}_SpikeMatrices.mat"
    if os.path.exists(p):
        file_path = p
        break

if not file_path:
    print("Could not find kl15 file.")
    exit()

print(f"Inspecting: {file_path}")

with h5py.File(file_path, 'r') as f:
    print("Top level keys:", list(f.keys()))
    if 'SpikeMatrices' in f:
        sm = f['SpikeMatrices']
        print("SpikeMatrices keys:", list(sm.keys()))
