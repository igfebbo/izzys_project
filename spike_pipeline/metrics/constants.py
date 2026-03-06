# Metric Thresholds
# Temporal Metrics
RP_VIOLATIONS_THRESHOLD = 0.2  # < 0.1 is strict
SNR_THRESHOLD = 5.0             # User request, > 5 is good
PRESENCE_RATIO_THRESHOLD = 0.6  # User request, > 0.9 is excellent
AMPLITUDE_CUTOFF_THRESHOLD = 0.1 # Allen good < 0.1

# Spatial Metrics (Allen Institute)
ISOLATION_DISTANCE_THRESHOLD = 10.0
D_PRIME_THRESHOLD = 2.0
L_RATIO_THRESHOLD = 0.1  # Low is good

# Cell Type Classification (Cortex)
# Peak-to-Valley (ms)
FS_PTV_MAX = 0.4  # Fast Spiking < 0.4ms
RS_PTV_MIN = 0.5  # Regular Spiking > 0.5ms
