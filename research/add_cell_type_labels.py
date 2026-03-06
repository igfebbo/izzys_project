import pandas as pd
import os
from spike_pipeline import io_utils

# Load config to get paths
params = io_utils.load_config("config.yaml")
params = io_utils.enrich_with_paths(params)

phy_output = os.path.join(params['output_path'], 'phy_output')
ptv_file = os.path.join(phy_output, 'cluster_peak_to_valley.tsv')
output_file = os.path.join(phy_output, 'cluster_cell_type.tsv')

# Load peak-to-valley data
ptv_data = pd.read_csv(ptv_file, sep='\t')

# Classify based on peak-to-valley duration
# FS: < 0.4 ms, RS: > 0.5 ms, Intermediate: 0.4-0.5 ms
def classify_cell_type(ptv_ms):
    if ptv_ms < 0.4:
        return 'FS'
    elif ptv_ms > 0.5:
        return 'RS'
    else:
        return 'Intermediate'

ptv_data['cell_type'] = ptv_data['peak_to_valley'].apply(classify_cell_type)

# Save as new TSV file
cell_type_output = ptv_data[['cluster_id', 'cell_type']]
cell_type_output.to_csv(output_file, sep='\t', index=False)

print(f"Cell type labels created: {output_file}")
print(f"   FS (Fast-Spiking): {(ptv_data['cell_type'] == 'FS').sum()} units")
print(f"   RS (Regular-Spiking): {(ptv_data['cell_type'] == 'RS').sum()} units")
print(f"   Intermediate: {(ptv_data['cell_type'] == 'Intermediate').sum()} units")
print("\nReload Phy to see the 'cell_type' column!")
