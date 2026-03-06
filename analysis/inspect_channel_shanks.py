import numpy as np
import os

path_map = "/mnt/multiverse/homes/izzy/data/if31/day_1/results_awake_VPM/kilosort4/sorter_output/channel_map.npy"
path_shanks = "/mnt/multiverse/homes/izzy/data/if31/day_1/results_awake_VPM/kilosort4/sorter_output/channel_shanks.npy"

if os.path.exists(path_map):
    chan_map = np.load(path_map)
    print(f"Channel Map Shape: {chan_map.shape}")
    print(f"Channel Map Content: {chan_map.flatten()}")

if os.path.exists(path_shanks):
    shanks = np.load(path_shanks)
    print(f"Shanks Shape: {shanks.shape}")
    print(f"Shank IDs: {shanks.flatten()}")
    unique = np.unique(shanks)
    print(f"Unique Shank IDs: {unique}")
    
    # Calculate which channels are on Shank 1
    # Assuming 'chan_map' is the original channel index?
    # Or assuming these arrays are parallel?
    
    # Create mask
    mask_shank1 = (shanks.flatten() == 1)
    chans_shank1 = chan_map.flatten()[mask_shank1]
    print(f"Channels on Shank 1: {chans_shank1}")
