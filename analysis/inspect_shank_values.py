import pandas as pd
for mouse in ['if31', 'if33']:
    p = f"/mnt/multiverse/homes/izzy/data/{mouse}/day_1/results_awake_VPM/phy_output/cluster_info.tsv"
    try:
        df = pd.read_csv(p, sep='\t')
        if 'sh' in df.columns:
            print(f"{mouse} 'sh' values: {df['sh'].unique()}")
        else:
            print(f"{mouse}: 'sh' column NOT found. Cols: {df.columns}")
    except Exception as e:
        print(f"Error reading {mouse}: {e}")
