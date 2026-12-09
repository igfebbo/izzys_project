import spikeinterface.full as si
import os
import pandas as pd
import shutil
import sys

# Get the path to the 'izzys_project' directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))

if project_root not in sys.path:
    sys.path.append(project_root)

from spike_pipeline.io import io_utils
from spike_pipeline.metrics import qualmetrics

# Script 02: Analysis & Advanced QC (Post Manual Curation)

try:
    print("Loading configuration...")
    config_path = os.path.join(project_root, "configs", "config.yaml")
    params = io_utils.load_config(config_path)
    params = io_utils.enrich_with_paths(params)
    
    phy_output_folder = os.path.join(params['output_path'], 'phy_output')
    print(f"Loading Phy results from: {phy_output_folder}")
    
    if not os.path.exists(phy_output_folder):
        print(f"Error: {phy_output_folder} does not exist. Run 01_run_sorting.py first.")
        exit(1)
        
    # Load the sorting as Curated by the user (reading cluster_group.tsv)
    # 1. Load Recording (Preprocessed/Baked)
    baked_folder = os.path.join(params['output_path'], 'preprocessed_baked')
    if os.path.exists(baked_folder):
        print("Loading recording...")
        recording = si.load_extractor(baked_folder)
        # The baked recording can contain every recording of the session (one SpikeInterface
        # segment each); 01 sorted only config 'recording'. Select the same one, as 01 does.
        n_segments = recording.get_num_segments()
        if n_segments > 1:
            segment_index = int(params["recording"]) - 1
            if not 0 <= segment_index < n_segments:
                raise ValueError(f"config recording {params['recording']} -> segment {segment_index}, "
                                 f"but the baked recording has {n_segments} segments")
            recording = recording.select_segments([segment_index])
            print(f"Baked recording has {n_segments} segments; using segment {segment_index} "
                  f"(recording {params['recording']}), as sorted by 01.")
    else:
        print("Error: Preprocessed recording data not found. Please re-run Step 01.")
        exit(1)
        
    # 2. Load Sorting (Phy)
    print("Loading curated sorting...")
    sorting_phy = si.read_phy(phy_output_folder) # Load all units first

    # read_phy() names units by their SpikeInterface id, NOT the Phy cluster_id shown in Phy and used
    # in cluster_info.tsv / cluster_group.tsv (the SI export renumbers clusters; mapping in
    # cluster_si_unit_ids.tsv). The Phy id is kept in the 'original_cluster_id' property.
    # Rename units to Phy ids so every selection and label below refers to the right cluster.
    phy_ids = [int(c) for c in sorting_phy.get_property("original_cluster_id")]
    assert len(set(phy_ids)) == len(phy_ids), "duplicate Phy cluster ids in read_phy output"
    sorting_phy = sorting_phy.rename_units(phy_ids)

    # Safety check: each unit's spike count must equal Phy's own count for that cluster_id
    n_phy = pd.read_csv(os.path.join(phy_output_folder, "cluster_info.tsv"), sep="\t") \
              .set_index("cluster_id")["n_spikes"]
    bad = [u for u in sorting_phy.unit_ids
           if len(sorting_phy.get_unit_spike_train(u)) != int(n_phy.loc[u])]
    if bad:
        raise ValueError(f"Spike counts do not match cluster_info.tsv for clusters {bad[:10]}")

    # 2b. Select every unit NOT labelled noise by eye.
    # Labelling convention: in Phy only 'good' or 'noise' is assigned by eye; 'mua' is the
    # OUTPUT of the spatial filter below. Re-reading 'mua' units here makes this script give
    # the same result however many times it is run, and lets a looser threshold promote
    # units back to 'good'.
    cluster_info_path = os.path.join(phy_output_folder, 'cluster_info.tsv')
    if not os.path.exists(cluster_info_path):
        print(f"Error: {cluster_info_path} not found.")
        exit(1)

    df_info = pd.read_csv(cluster_info_path, sep='\t')
    id_col = 'cluster_id' if 'cluster_id' in df_info.columns else 'id'
    candidate_groups = ['good', 'mua']
    candidate_ids_tsv = df_info[df_info['group'].isin(candidate_groups)][id_col].astype(int).tolist()

    # Intersect with available IDs in the sorting
    sorting_ids = sorting_phy.unit_ids
    candidate_ids = [cid for cid in candidate_ids_tsv if cid in sorting_ids]

    print(f"Units labelled good or mua (not noise) in TSV: {len(candidate_ids_tsv)}")
    print(f"Units actually present in sorting: {len(candidate_ids)}")

    if len(candidate_ids_tsv) != len(candidate_ids):
        missing = set(candidate_ids_tsv) - set(candidate_ids)
        print(f"Note: {len(missing)} units from TSV were not found in the sorting object (IDs: {sorted(list(missing))[:10]}...)")

    # Select available candidate units
    sorting_curated = sorting_phy.select_units(candidate_ids)
    
    print(f"Successfully loaded {len(sorting_curated.unit_ids)} units into SpikeInterface for analysis.")
    
    if len(sorting_curated.unit_ids) == 0:
        print("No units marked as 'good' found in the sorting. Stopping analysis.")
        exit(0)

    # --- QC Part 2: Spatial Metrics & Classification ---
    
    # Step 3: Spatial Analysis (PCA)
    print("\n--- STEP 3: Spatial Analysis (PCA) ---")
    spatial_analyzer, spatial_metrics = qualmetrics.compute_spatial_metrics(recording, sorting_curated, params)
    
    # Step 4: Spatial Filtering
    print("\n--- STEP 4: Spatial Filtering ---")
    good_ids_spatial, bad_ids_spatial = qualmetrics.filter_units_spatial(spatial_metrics)
    
    print(f"Of the manually curated units, {len(good_ids_spatial)} passed spatial isolation criteria.")
    
    # Step 5: Cell Type Classification
    print("\n--- STEP 5: Cell Type Classification ---")
    classified_df = qualmetrics.classify_cell_types(spatial_analyzer, spatial_metrics)
    
    # --- Update Phy Output with New Metrics ---
    print("\nUpdating Phy output files...")
    
    if os.path.exists(cluster_info_path):
        cluster_info = pd.read_csv(cluster_info_path, sep='\t')
        id_col = 'cluster_id' if 'cluster_id' in cluster_info.columns else 'id'
        
        # Prepare new data
        cols_to_add = ['isolation_distance', 'd_prime', 'l_ratio', 'cell_type', 'peak_to_valley']
        new_data = classified_df[cols_to_add].copy()
        new_data.index.name = id_col
        
        # Ensure Types Match
        if cluster_info[id_col].dtype != new_data.index.dtype:
            new_data.index = new_data.index.astype(cluster_info[id_col].dtype)

        # Drop existing columns if they exist
        for col in cols_to_add:
            if col in cluster_info.columns:
                cluster_info.drop(columns=[col], inplace=True)
                
        merged = cluster_info.merge(new_data, on=id_col, how='left')

        # Assign labels from the spatial filter: pass -> 'good', fail -> 'mua'.
        # Only units that went into the spatial analysis are touched; 'noise' is never changed.
        merged_ids = merged[id_col].astype(int)
        passed = set(int(u) for u in good_ids_spatial)
        failed = set(int(u) for u in bad_ids_spatial)
        n_promoted = ((merged['group'] == 'mua') & merged_ids.isin(passed)).sum()
        n_demoted = ((merged['group'] == 'good') & merged_ids.isin(failed)).sum()
        merged.loc[merged_ids.isin(passed), 'group'] = 'good'
        merged.loc[merged_ids.isin(failed), 'group'] = 'mua'
        print(f"Spatial QC: {len(passed)} good, {len(failed)} mua "
              f"(changes vs previous labels: {n_demoted} good->mua, {n_promoted} mua->good)")
        
        # --- FULL SYNC: Ensure cluster_group.tsv matches cluster_info.tsv ---
        cluster_group_path = os.path.join(phy_output_folder, 'cluster_group.tsv')
        if os.path.exists(cluster_group_path):
            print(f"Synchronizing all labels to {cluster_group_path}...")
            cg_df = pd.read_csv(cluster_group_path, sep='\t')
            cg_id_col = 'cluster_id' if 'cluster_id' in cg_df.columns else 'id'
            
            # Map the current labels from 'merged' back to 'cluster_group.tsv'
            label_mapping = dict(zip(merged[id_col], merged['group']))
            cg_df['group'] = cg_df[cg_id_col].map(label_mapping).fillna(cg_df['group'])
            
            cg_df.to_csv(cluster_group_path, sep='\t', index=False)
            print("✅ cluster_group.tsv synchronized.")

        merged.to_csv(cluster_info_path, sep='\t', index=False)
        print(f"✅ cluster_info.tsv updated with new metrics.")
    
    print("\nAnalysis Complete!")

except Exception as e:
    print(f"An error occurred: {e}")
    raise
