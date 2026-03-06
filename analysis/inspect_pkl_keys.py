import pickle

path = "/home/izzy/data/if31/day_1/analysis_1/if31_TSI_full_trial.pkl"
with open(path, 'rb') as f:
    data = pickle.load(f)

# Look at one responsive cluster's first bin detail keys
for cid, info in data['cluster_data'].items():
    if info.get('is_responsive'):
        details = info.get('bin_tsi_details', [])
        if details:
            print(f"Cluster {cid} keys in first bin detail:")
            print(details[0].keys())
        break
