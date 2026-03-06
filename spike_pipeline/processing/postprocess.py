def clean_sorting(sorting, recording, params):
    print("Computing firing rates...")
    
    total_duration = recording.get_total_duration()
    unit_ids = sorting.unit_ids
    
    # Calculate firing rates manually (avoids analyzer requirement)
    firing_rates = {}
    for unit_id in unit_ids:
        # Get total num spikes across all segments
        num_spikes = 0
        for segment_index in range(sorting.get_num_segments()):
            num_spikes += len(sorting.get_unit_spike_train(unit_id, segment_index=segment_index))
        firing_rates[unit_id] = num_spikes / total_duration
    
    # Get threshold from config (default to 0.1 Hz)
    min_rate = params['postprocessing'].get('min_firing_rate', 0.1)
    
    # Keep units that meet the threshold
    keep_units = [unit_id for unit_id in unit_ids if firing_rates[unit_id] >= min_rate]
    
    print(f"Filtering units: Keeping {len(keep_units)}/{len(unit_ids)} units with firing rate >= {min_rate} Hz")
    
    return sorting.select_units(keep_units)