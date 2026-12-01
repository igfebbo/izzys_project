from pathlib import Path
import pandas as pd

def file_paths(mouse_id, day, experiment, recording, excel_file_path):
    # Read the Excel sheet
    data = pd.read_excel(excel_file_path)

    # Filter the rows by mouse_id and day
    filtered_data = data[(data['mouse_id'] == mouse_id) & (data['day'] == day)]

    if filtered_data.empty:
        raise ValueError(f"No matching data found for mouse ID: {mouse_id}, day: {day}")

    # Extract the 'full_file' value (assuming one match)
    row = filtered_data.iloc[0]
    full_file = row['full_file']
    
    # Extract metadata fields
    conditions = row.get('conditions', 'unknown') # Dynamic folder name
    impedance_file = row.get('impedances', None)
    metadata = {
        'probe': row.get('probe', 'unknown'),
        'depth': row.get('depth(microns)', 'unknown'),
        'notes': row.get('notes', ''),
        'conditions': conditions,
        'impedance_file': str(impedance_file) if impedance_file else None
    }

    # Format folders
    day_folder = f"day_{day}"
    experiment_folder = f"experiment{experiment}"
    recording_folder = f"recording{recording}"

    # Define root directory
    root_dir = Path("/home/izzy/data")

    # Construct all paths
    base_path = root_dir / mouse_id / day_folder / full_file / "Record Node 101" / experiment_folder / recording_folder

    ksort_path = base_path / "continuous" / "Acquisition_Board-100.Rhythm Data" / "kilosort4"
    continuous_path = base_path / "continuous" / "Acquisition_Board-100.Rhythm Data" / "continuous.dat"
    ttl_folder_path = base_path / "events" / "Acquisition_Board-100.Rhythm Data" / "TTL"
    
    data_path = root_dir / mouse_id / day_folder / full_file
    
    # New Dynamic Output Path: results_{conditions}
    save_path = root_dir / mouse_id / day_folder / f"results_{conditions}"
    
    # New Metadata Path
    metadata_path = root_dir / mouse_id / day_folder / "recording_metadata"

    # Check existence and print
    if ksort_path.is_dir():
        print("Kilosort folder exists at the specified path.")
    else:
        print("Kilosort folder does not exist at the specified path.")

    if continuous_path.is_file():
        print("Continuous file exists at the specified path.")
    else:
        print("Continuous file does not exist at the specified path.")

    if ttl_folder_path.is_dir():
        print("TTL folder exists at the specified path.")
    else:
        print("TTL folder does not exist at the specified path.")

    if data_path.is_dir():
        print("Data folder exists at the specified path.")
    else:
        print("Data folder does not exist at the specified path.")

    return ksort_path, continuous_path, ttl_folder_path, data_path, save_path, metadata_path, metadata, base_path
