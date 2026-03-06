import scipy.io
import numpy as np

MAT_PATH = "/home/izzy/data/if46/day_2/analysis_1/if46_day_2_rateTablesPython_v7.mat"
data = scipy.io.loadmat(MAT_PATH)
rt = data["rateTables_for_python"]

# Get the RateTable for the first cluster as a sample
rate_table_sample = rt["RateTable"][0, 0][0, 0]
smooth_psth = rate_table_sample[0, 0]

print(f"Smooth PSTH type: {type(smooth_psth)}")
try:
    print(f"Dtype names: {smooth_psth.dtype.names}")
except:
    print("No dtype names found.")

print(f"Smooth PSTH shape: {smooth_psth.shape}")
print(f"Smooth PSTH content sample: {smooth_psth}")
