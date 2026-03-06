from spikeinterface.sorters import run_sorter, read_sorter_folder
import os

def run_kilosort4(recording, params):
    output_folder = os.path.join(params['output_path'], 'kilosort4')
    
    # Check if we can reuse existing sorting
    if os.path.exists(output_folder):
        print(f"Found existing Kilosort folder at {output_folder}. Attempting to load...")
        try:
            # We use read_sorter_folder which reads the SpikeInterface sorting object from the folder
            sorting = read_sorter_folder(output_folder)
            print("✅ Successfully loaded existing sorting!")
            return sorting
        except Exception as e:
            print(f"⚠️ Failed to load existing sorting: {e}. Re-running Kilosort4...")
    
    sorting = run_sorter(
        sorter_name='kilosort4',
        recording=recording,
        folder=output_folder,
        verbose=True,
        with_output=True,
        raise_error=True
    )
    return sorting
