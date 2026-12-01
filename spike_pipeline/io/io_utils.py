import yaml
from spikeinterface.extractors import read_openephys
from probeinterface import read_probeinterface
from .filepaths import file_paths
import os
import json
import xml.etree.ElementTree as ET

# Mapping of Excel nicknames to actual probe file paths
PROBE_MAP = {
    "H7_dual": "/home/izzy/ProbeChannelMaps/H7-ASSY-77.json",
    "H9_64": "/home/izzy/ProbeChannelMaps/H9-ASSY-77_2025_08_01.json"
}

def parse_impedance_xml(xml_path, threshold=1e6):
    """Returns channel IDs (e.g. 'CH23') with impedance magnitude above threshold.

    Uses the XML 'name' attribute, which matches Open Ephys channel IDs directly,
    rather than the 0-based 'number' attribute, so no index arithmetic is needed
    and the result does not depend on channel order in the recording.
    """
    if not xml_path or not os.path.exists(xml_path):
        return []
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        bad_channels = []
        
        for headstage in root.findall('HEADSTAGE'):
            for channel in headstage.findall('CHANNEL'):
                mag = float(channel.get('magnitude', 0))
                name = channel.get('name')
                if mag > threshold:
                    bad_channels.append(name)
        return bad_channels
    except Exception as e:
        print(f"[WARNING] Could not parse impedance XML: {e}")
        return []

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def enrich_with_paths(params):
    # Construct excel file path from user and metadata_filename
    user = params['user']
    metadata_filename = params.get('metadata_filename', 'metadata.xlsx')
    excel_file_path = f"/mnt/multiverse/homes/{user}/data/{metadata_filename}"

    ksort, continuous, ttl, data_path, save_path, metadata_path, metadata, base_path = file_paths(
        mouse_id=params['mouse_id'],
        day=params['day'],
        experiment=params['experiment'],
        recording=params['recording'],
        excel_file_path=excel_file_path
    )
    
    # 🪵 Print or log paths for verification
    print(f"[DEBUG] Raw Config Day: {params['day']}")
    print(f"[DEBUG] Kilosort path: {ksort}")
    print(f"[DEBUG] Continuous path: {continuous}")
    print(f"[DEBUG] TTL folder path: {ttl}")
    print(f"[DEBUG] Data path (top-level): {data_path}")
    print(f"[DEBUG] Recording path (base_path): {base_path}")
    print(f"[DEBUG] Save path (Results): {save_path}")
    print(f"[DEBUG] Metadata path: {metadata_path}")
    
    # Update params with paths
    params['recording_path'] = str(base_path)  # experiment<N>/recording<M> folder, not the whole session
    params['output_path'] = str(save_path) # Override config output_path with dynamic path
    params['conditions'] = metadata.get('conditions')
    
    # Dynamic Probe Selection
    probe_nickname = metadata.get('probe')
    if probe_nickname in PROBE_MAP:
        params['probe_path'] = PROBE_MAP[probe_nickname]
        print(f"[INFO] Using probe map: {params['probe_path']} (resolved from {probe_nickname})")
    else:
        # Fallback to config or default path if nickname not found
        params['probe_path'] = params.get('probe', {}).get('path', str(data_path / 'probe.json'))
        if probe_nickname:
            print(f"[WARNING] Probe nickname '{probe_nickname}' not found in PROBE_MAP. Falling back to default.")

    # Automated Bad Channel Detection from Impedance XML
    impedance_path = metadata.get('impedance_file')
    if impedance_path:
        print(f"[INFO] Checking impedance file: {impedance_path}")
        impedance_bad_channels = parse_impedance_xml(impedance_path)
        if impedance_bad_channels:
            print(f"[INFO] Auto-flagged {len(impedance_bad_channels)} channels from impedance: {impedance_bad_channels}")
            # Ensure preprocessing dict exists
            if 'preprocessing' not in params:
                params['preprocessing'] = {}
            # Merge with any existing manual IDs from config
            existing_bad = params['preprocessing'].get('bad_channel_ids', [])
            params['preprocessing']['bad_channel_ids'] = list(set(existing_bad + impedance_bad_channels))

    # Save Metadata to file
    os.makedirs(metadata_path, exist_ok=True)
    metadata_file = metadata_path / "metadata.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=4)
    print(f"[INFO] Saved recording metadata to: {metadata_file}")
    
    return params

import numpy as np
from probeinterface import Probe

def load_custom_probe(path):
    with open(path, 'r') as f:
        data = json.load(f)
    
    probe = Probe(ndim=2, si_units='um')
    
    # Extract positions
    xc = np.array(data['xc'])
    yc = np.array(data['yc'])
    positions = np.stack([xc, yc], axis=1)
    
    probe.set_contacts(positions=positions, shapes='circle', shape_params={'radius': 5})
    
    # Set probe geometry / shanks
    if 'kcoords' in data:
        shank_ids = np.array(data['kcoords'])
        probe.set_shank_ids(shank_ids)
    
    # Set device channel indices (chanMap)
    if 'chanMap' in data:
        device_channel_indices = np.array(data['chanMap'])
        probe.set_device_channel_indices(device_channel_indices)

    return probe

def load_recording(params):
    recording = read_openephys(params['recording_path'])

    probe_path = params.get('probe_path')
    if probe_path:
        # Try standard loader first, then custom
        try:
            probe = read_probeinterface(probe_path)
        except (KeyError, ValueError):
            print(f"Standard probe load failed, trying custom loader for {probe_path}")
            probe = load_custom_probe(probe_path)
            
        recording = recording.set_probe(probe)

    return recording

def save_sorting(sorting, params):
    output_folder = os.path.join(params['output_path'], 'sorting_output')
    os.makedirs(output_folder, exist_ok=True)
    sorting.save(folder=output_folder, format='numpy_folder', overwrite=True)


# Files/folders Phy creates when a folder is opened ('.phy', 'phy.log') or saved
# ('cluster_info.tsv'). A fresh export_to_phy output contains none of them.
PHY_SESSION_MARKERS = ['.phy', 'phy.log', 'cluster_info.tsv']

def check_phy_folder_overwritable(phy_folder):
    """Stop if phy_folder has been opened in Phy, to protect manual curation.

    A folder that was exported but never opened is safe to overwrite.
    """
    found = [m for m in PHY_SESSION_MARKERS if os.path.exists(os.path.join(phy_folder, m))]
    if found:
        raise RuntimeError(
            f"Refusing to overwrite {phy_folder}: it has been opened in Phy "
            f"(found {found}) and may contain manual curation.\n"
            f"To re-export, rename it first, e.g.:\n"
            f"  mv '{phy_folder}' '{phy_folder}_curated_YYYY-MM-DD'")

