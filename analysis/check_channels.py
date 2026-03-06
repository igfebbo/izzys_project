import pandas as pd
path = "/mnt/multiverse/homes/izzy/data/if31/day_1/results_awake_VPM/phy_output/cluster_info.tsv"
try:
    df = pd.read_csv(path, sep='\t')
    if 'ch' in df.columns:
        print(f"if31 Channel Range: {df['ch'].min()} to {df['ch'].max()}")
        print(f"Unique Channels: {len(df['ch'].unique())}")
    else:
        print("No 'ch' column found.")
except Exception as e:
    print(e)
