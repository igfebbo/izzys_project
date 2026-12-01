from spike_pipeline import io_utils, preprocess, run_sorting, postprocess, qualmetrics
import spikeinterface.full as si
import os
import shutil
import pandas as pd

try:
    print("Loading configuration...")
    params = io_utils.load_config("config.yaml")
    params = io_utils.enrich_with_paths(params)
    
    print(f"Loading recording from {params['recording_path']}...")
    recording = io_utils.load_recording(params)
    print(f"Recording loaded: {recording}")

    print("Preprocessing recording...")
    recording_preprocessed = preprocess.preprocess_recording(recording, params)
    
    # --- New Optimization: Recording Baking ---
    # We save the filtered/CMR data to a simple binary file. 
    # This prevents re-calculating the filters for every unit during analysis.
    baked_folder = os.path.join(params['output_path'], 'preprocessed_baked')
    if os.path.exists(baked_folder):
        print(f"Loading already 'baked' (preprocessed) data from {baked_folder}")
        recording_final = si.load_extractor(baked_folder)
    else:
        print(f"Baking recording to binary for high-speed analysis (using 4 cores)...")
        # n_jobs=4 keeps us polite to coworkers while speed up by 4x
        recording_final = recording_preprocessed.save(folder=baked_folder, n_jobs=4, chunk_duration='1s')
    
    print(f"Preprocessing complete.")
    
    print("Running Kilosort4...")
    sorting = run_sorting.run_kilosort4(recording_final, params)
    
    print("Postprocessing sorting...")
    sorting_clean = postprocess.clean_sorting(sorting, recording_final, params)
    
    # --- NEW: Staged Quality Control Pipeline ---
    
    # Step 1: Temporal Metrics (ISI, SNR, Presence) - Fast, no PCA
    print("\n--- STEP 1: Temporal Metrics ---")
    temp_analyzer, temp_metrics = qualmetrics.compute_temporal_metrics(recording_final, sorting_clean, params)
    
    # Step 2: Temporal Filter
    print("\n--- STEP 2: Temporal Filtering ---")
    good_ids_temp, bad_ids_temp = qualmetrics.filter_units_temporal(temp_metrics)
    
    # Save rejected units for validation
    rejected_df = temp_metrics.loc[bad_ids_temp]
    rejected_path = os.path.join(params['output_path'], 'rejected_temporal_units.csv')
    rejected_df.to_csv(rejected_path)
    print(f"Saved {len(bad_ids_temp)} rejected units to {rejected_path}")
    
    # Keep only temporally good units for downstream (Expensive) analysis
    sorting_temp_clean = sorting_clean.select_units(good_ids_temp)
    print(f"Propagating {len(good_ids_temp)} units to Spatial Analysis/PCA...")
    
    if len(good_ids_temp) == 0:
        print("NO UNITS PASSED TEMPORAL FILTERS. Stopping pipeline.")
        exit(0)

    # Step 3: Spatial Metrics (Isolation, d-prime) - Requires PCA
    print("\n--- STEP 3: Spatial Analysis (PCA) ---")
    # This creates a new analyzer and computes PCA *only* for the good units
    spatial_analyzer, spatial_metrics = qualmetrics.compute_spatial_metrics(recording_final, sorting_temp_clean, params)
    
    # Step 4: Spatial Filtering
    print("\n--- STEP 4: Spatial Filtering ---")
    good_ids_spatial, bad_ids_spatial = qualmetrics.filter_units_spatial(spatial_metrics)
    
    # Mark units in the sorting object for Phy
    # 'group' property: 'good' (passed all), 'mua' (passed temporal, failed spatial)
    print("Assigning 'good'/'mua' labels based on spatial metrics...")
    sorting_temp_clean.set_property('group', ['good' if uid in good_ids_spatial else 'mua' for uid in sorting_temp_clean.unit_ids])
    
    # Step 5: Cell Type Classification
    print("\n--- STEP 5: Cell Type Classification ---")
    # This computes peak_to_valley and assigns FS/RS/Intermediate
    classified_df = qualmetrics.classify_cell_types(spatial_analyzer, spatial_metrics)
    
    # Add cell_type as a property so it exports to Phy
    sorting_temp_clean.set_property('cell_type', [classified_df.loc[uid, 'cell_type'] for uid in sorting_temp_clean.unit_ids])

    print("\nSaving final results...")
    # Save the 'temp_clean' sorting, which includes good+mua (but excludes noise)
    io_utils.save_sorting(sorting_temp_clean, params)

    print("Exporting to Phy for manual curation...")
    from spikeinterface.exporters import export_to_phy
    import shutil
    
    phy_output_folder = os.path.join(params['output_path'], 'phy_output')
    if os.path.exists(phy_output_folder):
        shutil.rmtree(phy_output_folder)
    
    # Export the spatial analyzer (which matches sorting_temp_clean)
    export_to_phy(
        sorting_analyzer=spatial_analyzer,
        output_folder=phy_output_folder,
        compute_pc_features=True, 
        compute_amplitudes=True,
        copy_binary=True,
        n_jobs=4
    )
    
    # Patch the classified metrics into cluster_info.tsv for easy viewing
    cluster_info_path = os.path.join(phy_output_folder, 'cluster_info.tsv')
    if os.path.exists(cluster_info_path):
        cluster_info = pd.read_csv(cluster_info_path, sep='\t')
        # Merge our rigorous metrics
        # classified_df has index=unit_id. 
        # cluster_info has 'cluster_id' (or 'id') column.
        id_col = 'cluster_id' if 'cluster_id' in cluster_info.columns else 'id'
        
        # Ensure indices match
        classified_df.index.name = id_col
        
        # Merge all new columns (cell_type, peak_to_valley, bursting_score if exists)
        cols_to_add = [c for c in classified_df.columns if c not in cluster_info.columns]
        if cols_to_add:
            merged = cluster_info.merge(classified_df[cols_to_add], left_on=id_col, right_index=True, how='left')
            merged.to_csv(cluster_info_path, sep='\t', index=False)
            print(f"Enhanced cluster_info.tsv with: {cols_to_add}")

    print("Pipeline completed successfully!")

except Exception as e:
    print(f"An error occurred: {e}")
    raise
