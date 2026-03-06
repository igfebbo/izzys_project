
import pandas as pd
import os
import yaml
from spike_pipeline import io_utils

# Paths
base_folder = "/home/izzy/data/if46/day_2/results_awake cortex"
phy_folder = os.path.join(base_folder, "phy_output")
rejected_csv = os.path.join(base_folder, "rejected_temporal_units.csv")
mapping_tsv = os.path.join(phy_folder, "cluster_si_unit_ids.tsv")
cluster_group_tsv = os.path.join(phy_folder, "cluster_group.tsv")

print("--- Fixing Phy Labels ---")

# 1. Load Rejected List (SI Unit IDs)
rejected_df = pd.read_csv(rejected_csv)
# The first column is the SI Unit ID (it might be unnamed or 'Unnamed: 0')
# Let's inspect columns or assume first column is index if it looks like ID
bad_si_ids = set(rejected_df.iloc[:, 0].values)
print(f"Loaded {len(bad_si_ids)} rejected SI units.")

# 2. Load Mapping (Cluster ID -> SI Unit ID)
# If file doesn't exist, assume 1:1 if IDs are integers
if os.path.exists(mapping_tsv):
    mapping_df = pd.read_csv(mapping_tsv, sep='\t')
    # Create dict: cluster_id -> si_unit_id
    cluster_to_si = dict(zip(mapping_df['cluster_id'], mapping_df['si_unit_id']))
    print(f"Loaded mapping for {len(cluster_to_si)} clusters.")
else:
    print("No mapping file found. Assuming Cluster ID == SI Unit ID.")
    # We need to know all cluster IDs. We can check cluster_group.tsv
    cg_df = pd.read_csv(cluster_group_tsv, sep='\t')
    cluster_to_si = {cid: cid for cid in cg_df['cluster_id'].values}

# 3. Generate correct labels
labels = {}
good_count = 0
noise_count = 0

for cluster_id, si_unit_id in cluster_to_si.items():
    if si_unit_id in bad_si_ids:
        labels[cluster_id] = 'noise'
        noise_count += 1
    else:
        labels[cluster_id] = 'good'
        good_count += 1

print(f"Determined {good_count} good and {noise_count} noise labels.")

# 4. Update cluster_group.tsv
cg_df = pd.read_csv(cluster_group_tsv, sep='\t')
cg_df['group'] = cg_df['cluster_id'].map(labels).fillna('unsorted')
cg_df.to_csv(cluster_group_tsv, sep='\t', index=False)

print(f"✅ Updated {cluster_group_tsv}")
