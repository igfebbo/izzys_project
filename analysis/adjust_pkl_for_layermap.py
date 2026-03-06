import pickle
import os

file_path = "/home/izzy/data/if46/day_2/analysis_1/if46_TSI_full_trial_consecbins.pkl"

# 1. Load the existing data
with open(file_path, 'rb') as f:
    data = pickle.load(f)

# 2. Define your alignment parameters
shift = 60
atlas_layers = [
    {"name": "L1",   "top": 0,    "bottom": 141},
    {"name": "L2/3", "top": 141,  "bottom": 419},
    {"name": "L4",   "top": 419,  "bottom": 626},
    {"name": "L5a",  "top": 626,  "bottom": 733},
    {"name": "L5b",  "top": 733,  "bottom": 1006},
    {"name": "L6a",  "top": 1006, "bottom": 1294},
    {"name": "L6b",  "top": 1294, "bottom": 1366},
]

def get_layer_name(p_depth):
    c_depth = p_depth - shift
    
    # --- Option 1: Catch superficial clusters ---
    # If c_depth is negative, it's above our 0-point, call it L1
    if c_depth < 0:
        return "L1"
    
    for l in atlas_layers:
        if l['top'] <= c_depth <= l['bottom']:
            return l['name']
            
    return "WM" if c_depth > 1366 else "L1"

# 3. Inject the new metadata
for cid, info in data['cluster_data'].items():
    c_depth = info['depth'] - shift
    info['cortical_depth'] = c_depth
    info['layer'] = get_layer_name(info['depth'])

# 4. Save the updated file
save_path = file_path.replace(".pkl", "_aligned.pkl")
with open(save_path, 'wb') as f:
    pickle.dump(data, f)

print(f"Success! {len(data['cluster_data'])} clusters updated.")
print(f"L1 now includes units up to {shift}µm above the original surface.")