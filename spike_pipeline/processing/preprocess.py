from spikeinterface.preprocessing import bandpass_filter, phase_shift, common_reference
import spikeinterface.preprocessing as spre

def preprocess_recording(recording, params):
    print("--- Preprocessing Steps ---")
    
    # 1. Phase Shift (Align channels in time if they are sampled sequentially)
    # Check if 'inter_sample_shift' property exists (common in high-density probes)
    if recording.get_property('inter_sample_shift') is not None:
        print("Applying phase shift (time alignment)...")
        recording = phase_shift(recording)
    
    # 2. Bandpass Filter (300-6000 Hz)
    if params['preprocessing'].get('filter', True):
        freq_min = params['preprocessing'].get('freq_min', 300)
        freq_max = params['preprocessing'].get('freq_max', 6000)
        print(f"Applying Bandpass Filter ({freq_min}-{freq_max} Hz)...")
        recording = bandpass_filter(recording, freq_min=freq_min, freq_max=freq_max)

    # 3. Bad Channel Detection
    print("Detecting bad channels...")
    # auto_bad_channel_ids will be strings (e.g., 'CH23')
    auto_bad_channel_ids, channel_labels = spre.detect_bad_channels(recording, method="coherence+psd")
    
    # Manual bad channels (from impedance XML and/or config) are channel IDs, e.g. 'CH23'
    manual_bad_ids = list(params['preprocessing'].get('bad_channel_ids', []))

    # Fail loudly if any ID is not in this recording (naming mismatch, wrong probe map,
    # or an old-style integer index in config.yaml) instead of silently skipping it
    all_channel_ids = [str(c) for c in recording.get_channel_ids()]
    unknown = [c for c in manual_bad_ids if str(c) not in all_channel_ids]
    if unknown:
        raise ValueError(
            f"Bad channel IDs not found in recording: {unknown}. "
            f"Expected IDs like {all_channel_ids[:3]}...")
    
    # Merge them (using set to remove duplicates)
    bad_channel_ids = list(set(list(auto_bad_channel_ids) + list(manual_bad_ids)))
    
    if len(bad_channel_ids) > 0:
        # Check for overlap to explain to user
        overlap = set(auto_bad_channel_ids).intersection(set(manual_bad_ids))
        print(f"⚠️ FOUND {len(bad_channel_ids)} UNIQUE BAD CHANNELS")
        if overlap:
            print(f"Note: {len(overlap)} channels were caught by BOTH impedance and auto-detection: {list(overlap)}")
        
        print(f"Final Bad channel IDs to interpolate: {bad_channel_ids}")
        # Interpolate bad channels so they don't break spatial sorters (like Kilosort)
        print("Interpolating bad channels...")
        recording = spre.interpolate_bad_channels(recording, bad_channel_ids)
    else:
        print("✅ No bad channels detected!")

    # 4. Common Median Reference (CMR)
    # Reduces shared noise across the probe
    print("Applying Common Median Reference (CMR)...")
    recording = common_reference(recording, reference='global', operator='median')

    return recording
