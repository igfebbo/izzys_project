import pickle

path = "/mnt/multiverse/homes/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial_FDR_0.01.pkl"
with open(path, 'rb') as f:
    data = pickle.load(f)

print(f"Type: {type(data)}")
if isinstance(data, dict):
    print(f"Keys: {list(data.keys())[:5]}")
    if 'cluster_data' in data:
        print(f"Cluster Data Keys (CIDs): {list(data['cluster_data'].keys())[:5]}")
    else:
        # Check if root keys are CIDs
        try:
            k = list(data.keys())[0]
            if isinstance(k, int): print("Root keys are CIDs.")
        except: pass
