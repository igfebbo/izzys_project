import spikeinterface.full as si
import os
import shutil
import pandas as pd
import sys

# Get the path to the 'izzys_project' directory
# This assumes 'analysis' is inside 'izzys_project'
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))

if project_root not in sys.path:
    sys.path.append(project_root)

from spike_pipeline.io import io_utils
from spike_pipeline.processing import preprocess, run_sorting, postprocess
from spike_pipeline.metrics import qualmetrics

# Script 01: Sorting & Initial QC (Preparation for Manual Curation)

try:
    print("Loading configuration...")
    config_path = os.path.join(project_root, "configs", "config.yaml")
    params = io_utils.load_config(config_path)
    params = io_utils.enrich_with_paths(params)

    # Check now, not after sorting: stop if the Phy export at the end would
    # overwrite a folder that has already been curated
    phy_output_folder = os.path.join(params['output_path'], 'phy_output')
    io_utils.check_phy_folder_overwritable(phy_output_folder)

    print(f"Loading recording from {params['recording_path']}...")
    recording = io_utils.load_recording(params)
    print(f"Recording loaded: {recording}")

    print("Preprocessing recording...")
    recording_preprocessed = preprocess.preprocess_recording(recording, params)
    
    # Recording Baking
    baked_folder = os.path.join(params['output_path'], 'preprocessed_baked')
    if os.path.exists(baked_folder):
        print(f"Loading already 'baked' (preprocessed) data from {baked_folder}")
        recording_final = si.load_extractor(baked_folder)
    else:
        print(f"Baking recording to binary for high-speed analysis (using 4 cores)...")
        recording_final = recording_preprocessed.save(folder=baked_folder, n_jobs=4, chunk_duration='1s')
    
    print(f"Preprocessing complete.")
    
    print("Running Kilosort4...")
    sorting = run_sorting.run_kilosort4(recording_final, params)
    
    print("Postprocessing sorting...")
    sorting_clean = postprocess.clean_sorting(sorting, recording_final, params)
    
    # --- QC Part 1: Temporal Metrics & Labeling ---
    
    print("\n--- STEP 1: Temporal Metrics (ISI, SNR, Presence) ---")
    # Computes basic metrics on ALL units
    temp_analyzer, temp_metrics = qualmetrics.compute_temporal_metrics(recording_final, sorting_clean, params)
    
    print("\n--- STEP 2: Temporal Auto-Labeling ---")
    # Identify which units PASS the criteria
    good_ids_temp, bad_ids_temp = qualmetrics.filter_units_temporal(temp_metrics)
    
    # Save rejected units list for reference
    rejected_df = temp_metrics.loc[bad_ids_temp]
    rejected_path = os.path.join(params['output_path'], 'rejected_temporal_units.csv')
    rejected_df.to_csv(rejected_path)
    print(f"Saved {len(bad_ids_temp)} rejected units to {rejected_path}")
    
    # Assign labels for Phy
    # 'group' is the standard property Phy uses for "Good", "MUA", "Noise"
    # We will label passing units as 'unsorted' (or 'good'?) and failing as 'noise'.
    # Usually 'good'/'mua'/'noise' are the standard. Let's start passing units as 'good' 
    # so the user just has to demote the bad ones they find.
    
    labels = []
    for unit_id in sorting_clean.unit_ids:
        if unit_id in good_ids_temp:
            labels.append('good')
        else:
            labels.append('noise')
            
    sorting_clean.set_property('group', labels)
    
    print("Exporting to Phy for Manual Curation...")
    from spikeinterface.exporters import export_to_phy
    
    if os.path.exists(phy_output_folder):
        # Re-check in case the folder was opened in Phy while this script was running
        io_utils.check_phy_folder_overwritable(phy_output_folder)
        shutil.rmtree(phy_output_folder)
    
    # Export WITHOUT expensive PCA (compute_pc_features=False)
    # This keeps the export fast. The user validates based on waveforms and CCGs in Phy.
    export_to_phy(
        sorting_analyzer=temp_analyzer,
        output_folder=phy_output_folder,
        compute_pc_features=False, 
        compute_amplitudes=True,
        copy_binary=True,
        n_jobs=4
    )
    
    # --- CRITICAL FIX: Manually enforce labels in cluster_group.tsv ---
    # Sometimes properties set on the sorting object don't propagate to the analyzer/export dynamically.
    # And there can be ID remapping (Phy Cluster ID != SI Unit ID).
    print("Forcing labels into cluster_group.tsv (handling ID mapping)...")
    cluster_group_path = os.path.join(phy_output_folder, 'cluster_group.tsv')
    mapping_path = os.path.join(phy_output_folder, 'cluster_si_unit_ids.tsv')
    
    # Load the generated TSV
    cg_df = pd.read_csv(cluster_group_path, sep='\t')
    
    # Determine Mapping: Cluster ID -> SI Unit ID
    cluster_to_si = {}
    if os.path.exists(mapping_path):
        print(f"Loading mapping from {mapping_path}")
        mapping_df = pd.read_csv(mapping_path, sep='\t')
        cluster_to_si = dict(zip(mapping_df['cluster_id'], mapping_df['si_unit_id']))
    else:
        print("No mapping file found. Assuming Cluster ID == SI Unit ID.")
        cluster_to_si = {cid: cid for cid in cg_df['cluster_id'].values}
        
    # Create mapping: Cluster ID -> Label (based on SI ID)
    # valid_ids are in good_ids_temp (SI Unit IDs)
    label_map = {}
    for cluster_id, si_unit_id in cluster_to_si.items():
        if si_unit_id in good_ids_temp:
            label = 'good'
        else:
            # If it's not in good_ids, it's noise (since we filtered processing earlier)
            label = 'noise'
        label_map[cluster_id] = label
        
    # Update the group column
    cg_df['group'] = cg_df['cluster_id'].map(label_map).fillna('unsorted')
    
    cg_df.to_csv(cluster_group_path, sep='\t', index=False)
    print(f"Updated {cluster_group_path} with correct mapped labels.")
    
    # --- FIX .npy Shapes for Phy ---
    # Phy expects (N,) but SI sometimes exports (N, 1)
    for npy_name in ['amplitudes.npy', 'spike_times.npy', 'spike_clusters.npy', 'spike_templates.npy']:
        npy_path = os.path.join(phy_output_folder, npy_name)
        if os.path.exists(npy_path):
            import numpy as np
            data = np.load(npy_path)
            if data.ndim > 1:
                print(f"Flattening {npy_name} from {data.shape}...")
                np.save(npy_path, data.flatten())
                print(f"✅ Flattened {npy_name}")
    
    print(f"\n✅ SUCCESS! Data exported to: {phy_output_folder}")
    print("INSTRUCTIONS:")
    print("1. Open Phy: `phy template-gui params.py` in that folder.")
    print("2. 'Noise' units (failed temporal QC) are already labeled 'noise'.")
    print("3. Validate the 'good' units. Mark any artifacts/MUA as 'noise' or 'mua'.")
    print("4. Save (Ctrl+S).")
    print("5. Run `python 02_run_analysis.py` to continue with PCA and Spatial metrics.")

except Exception as e:
    print(f"An error occurred: {e}")
    raise
