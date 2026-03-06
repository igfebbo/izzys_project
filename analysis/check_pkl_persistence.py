import pickle

file_path = "/home/izzy/data/if46/day_2/analysis_1/if46_TSI_full_trial.pkl"
with open(file_path, 'rb') as f:
    data = pickle.load(f)

shift = 60
# ... (atlas_layers definition remains the same) ...

for cid, info in data['cluster_data'].items():
    info['cortical_depth'] = info['depth'] - shift
    info['layer'] = get_layer_name(info['depth'])
    
    # Ensure every 'good' persistent cell is flagged for the heatmap
    # even if 'is_responsive' is False
    if info['status'] == 'persistent':
        info['is_persistent_only'] = True 
    else:
        info['is_persistent_only'] = False

save_path = file_path.replace(".pkl", "_aligned.pkl")
with open(save_path, 'wb') as f:
    pickle.dump(data, f)