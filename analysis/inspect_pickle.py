import pickle
import pandas as pd
import numpy as np

path = "/home/izzy/data/kathis_POm_clusters_FDR.0.1/kl15_day_1_POm_TSI.pkl"

with open(path, 'rb') as f:
    data = pickle.load(f)

print(f"Data type: {type(data)}")
print(f"Data content summary: {data}")

if isinstance(data, dict):
    print(f"Keys: {list(data.keys())[:5]}")
    # Check if keys are CIDs
elif isinstance(data, list):
    print(f"List length: {len(data)}")
    print(f"First 5 items: {data[:5]}")
