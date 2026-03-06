import pickle

path = "/home/izzy/data/kathis_POm_clusters_FDR.0.1/kl15_day_1_POm_TSI.pkl"
with open(path, 'rb') as f:
    data = pickle.load(f)

cd = data['cluster_data']
print(f"cluster_data type: {type(cd)}")

if isinstance(cd, dict):
    print(f"Keys (possible CIDs): {list(cd.keys())[:5]}")
