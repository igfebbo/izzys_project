import pickle
import os

MOUSE = "if46"
DAY = 2
PKL_PATH = f"/home/izzy/data/{MOUSE}/day_{DAY}/analysis_1/{MOUSE}_TSI_full_trial_consecbins_aligned.pkl"

if not os.path.exists(PKL_PATH):
    print(f"File not found: {PKL_PATH}")
    exit()

with open(PKL_PATH, "rb") as f:
    data = pickle.load(f)

cluster_dict = data['cluster_data']

unresponsive_count = 0
unresponsive_with_layer = 0

print(f"Total clusters: {len(cluster_dict)}")

sample_unresponsive = None

for cid, info in cluster_dict.items():
    if info.get('status') == 'unresponsive':
        unresponsive_count += 1
        if 'layer' in info:
            unresponsive_with_layer += 1
            if sample_unresponsive is None:
                sample_unresponsive = info

print(f"Unresponsive clusters: {unresponsive_count}")
print(f"Unresponsive clusters with layer info: {unresponsive_with_layer}")

if sample_unresponsive:
    print("Sample unresponsive cluster keys:", sample_unresponsive.keys())
