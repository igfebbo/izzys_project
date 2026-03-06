import spikeinterface.full as si
import os
import numpy as np
import pandas as pd
import shutil
from . import constants

def compute_temporal_metrics(recording, sorting, params):
    """
    Step 1: Compute basic temporal metrics (ISI, SNR, Presence Ratio) for ALL units.
    Does NOT require PCA, so it is fast.
    """
    print("--- Computing Temporal Metrics (Step 1/3) ---")
    
    # We need a basic analyzer for waveforms and templates, but NO PCA yet.
    analyzer_folder = os.path.join(params['output_path'], 'sorting_analyzer_temporal')
    
    if os.path.exists(analyzer_folder):
        shutil.rmtree(analyzer_folder)
        
    print(f"Creating temporal analyzer at {analyzer_folder}")
    analyzer = si.create_sorting_analyzer(sorting, recording, 
                                          format="binary_folder",
                                          folder=analyzer_folder,
                                          sparse=True,
                                          overwrite=True)
    
    # Compute necessary extensions
    if not analyzer.has_extension("random_spikes"):
        analyzer.compute("random_spikes", method="uniform", max_spikes_per_unit=500)
    if not analyzer.has_extension("waveforms"):
        analyzer.compute("waveforms", ms_before=1., ms_after=2.)
    if not analyzer.has_extension("templates"):
        analyzer.compute("templates", operators=["average", "std", "median"])
    if not analyzer.has_extension("noise_levels"):
        analyzer.compute("noise_levels")
    if not analyzer.has_extension("spike_amplitudes"):
        analyzer.compute("spike_amplitudes")
        
    # Compute Temporal Metrics
    print("Calculating SNR, RP violations, Presence Ratio, Amplitude Cutoff...")
    metrics_names = ['snr', 'rp_violation', 'presence_ratio', 'amplitude_cutoff']
    metrics = analyzer.compute("quality_metrics", metric_names=metrics_names)
    metrics_df = metrics.get_data()
    
    return analyzer, metrics_df

def filter_units_temporal(metrics_df):
    """
    Step 2: Filter units based on temporal metrics.
    Returns:
        valid_unit_ids: list of unit IDs that passed.
        rejected_unit_ids: list of unit IDs that failed.
    """
    print("--- Filtering Units (Temporal) ---")
    print(f"Available metrics: {metrics_df.columns.tolist()}")
    
    # Apply thresholds from constants
    query = (
        f"rp_contamination < {constants.RP_VIOLATIONS_THRESHOLD} and "
        f"snr > {constants.SNR_THRESHOLD} and "
        f"presence_ratio > {constants.PRESENCE_RATIO_THRESHOLD} and "
        f"amplitude_cutoff < {constants.AMPLITUDE_CUTOFF_THRESHOLD}"
    )
    
    valid_units = metrics_df.query(query)
    valid_unit_ids = valid_units.index.tolist()
    rejected_unit_ids = metrics_df.index.difference(valid_units.index).tolist()
    
    print(f"Temporal Filter: Kept {len(valid_unit_ids)}/{len(metrics_df)} units.")
    print(f"Rejected {len(rejected_unit_ids)} units.")
    
    return valid_unit_ids, rejected_unit_ids

def compute_spatial_metrics(recording, sorting_clean, params):
    """
    Step 3: Compute spatial metrics (Isolation, d-prime) on CLEAN units only.
    Requires PCA.
    """
    print("--- Computing Spatial Metrics (Step 3/3) ---")
    
    analyzer_folder = os.path.join(params['output_path'], 'sorting_analyzer_spatial')
    if os.path.exists(analyzer_folder):
        shutil.rmtree(analyzer_folder)
        
    print(f"Creating spatial analyzer (with PCA) at {analyzer_folder}")
    analyzer = si.create_sorting_analyzer(sorting_clean, recording, 
                                          format="binary_folder",
                                          folder=analyzer_folder,
                                          sparse=True,
                                          overwrite=True)
    
    # Compute everything needed for spatial metrics
    analyzer.compute("random_spikes", method="uniform", max_spikes_per_unit=500)
    analyzer.compute("waveforms", ms_before=1., ms_after=2.)
    analyzer.compute("templates", operators=["average", "std", "median"])
    analyzer.compute("noise_levels")
    
    print("Computing Principal Components...")
    analyzer.compute("principal_components", n_components=3, mode="by_channel_local", n_jobs=4)
    
    print("Calculating Isolation Distance, L-Ratio, d-prime...")
    metrics_names = ['isolation_distance', 'l_ratio', 'd_prime']
    metrics = analyzer.compute("quality_metrics", metric_names=metrics_names, n_jobs=4)
    metrics_df = metrics.get_data()
    
    return analyzer, metrics_df

def filter_units_spatial(metrics_df):
    """
    Step 4: Filter units based on spatial metrics.
    """
    print("--- Filtering Units (Spatial) ---")
    
    query = (
        f"isolation_distance > {constants.ISOLATION_DISTANCE_THRESHOLD} and "
        f"d_prime > {constants.D_PRIME_THRESHOLD}"
    )
    
    valid_units = metrics_df.query(query)
    valid_unit_ids = valid_units.index.tolist()
    rejected_unit_ids = metrics_df.index.difference(valid_units.index).tolist()
    
    print(f"Spatial Filter: Kept {len(valid_unit_ids)}/{len(metrics_df)} units.")
    
    return valid_unit_ids, rejected_unit_ids

def get_cell_type(row):
    """Helper for FS/RS classification"""
    ptv_ms = row['peak_to_valley']
    if ptv_ms < constants.FS_PTV_MAX:
        return 'FS'
    elif ptv_ms > constants.RS_PTV_MIN:
        return 'RS'
    else:
        return 'Intermediate'

def classify_cell_types(analyzer, metrics_df):
    """
    Step 5: Classify Cortex units.
    """
    print("--- Classifying Cell Types ---")
    
    if not analyzer.has_extension("template_metrics"):
        analyzer.compute("template_metrics", metric_names=['peak_to_valley'])
        
    valid_metrics = analyzer.get_extension('template_metrics').get_data()
    valid_metrics['peak_to_valley'] = valid_metrics['peak_to_valley'] * 1000 # Convert to ms
    
    # Merge with existing metrics
    full_df = pd.concat([metrics_df, valid_metrics], axis=1)
    
    full_df['cell_type'] = full_df.apply(get_cell_type, axis=1)
    
    counts = full_df['cell_type'].value_counts()
    print(f"Classification Results: {counts.to_dict()}")
    
    return full_df
