import pandas as pd
import numpy as np

# Load Excel file
df = pd.read_excel('/home/izzy/izzys_project/spike_pipeline/firing_table.xlsx')

# Remove any stray quotes in the strings
df['BlockNames'] = df['BlockNames'].str.replace("'", "").str.strip()
df['Stimulus'] = df['Stimulus'].str.replace("'", "").str.strip()

# Extract numeric laser power from the 'BlockNames' column
# This will produce NaN for the baseline rows (no laser)
df['LaserPower_mW'] = (
    df['BlockNames']
    .str.extract(r'(\d+\.?\d*)mW')      # extract number before 'mW'
    .astype(float)
)

# Check the structure
print(df.head())
# Separate baseline rows
baseline_df = df[df['BlockNames'].str.contains('Baseline', case=False)]
baseline_df = baseline_df[['ClusterID', 'BaselineMean']]
baseline_df = baseline_df.rename(columns={'BaselineMean': 'FR_baseline'})

# Get the laser-stimulated rows
laser_df = df[~df['BlockNames'].str.contains('Baseline', case=False)].copy()
laser_df = laser_df.rename(columns={'BaselineMean': 'FR_baseline_window', 'MaxFR_Hz': 'FR_response'})

# Merge baseline mean for each cluster
laser_df = laser_df.merge(baseline_df, on='ClusterID', how='left')

# If your 'BaselineMean' column is already the same across all rows per cluster, you could skip the merge.
laser_df['MI'] = (
    (laser_df['FR_response'] - laser_df['FR_baseline']) /
    (laser_df['FR_response'] + laser_df['FR_baseline'])
)
laser_df.replace([np.inf, -np.inf], np.nan, inplace=True)
import matplotlib.pyplot as plt

plt.figure(figsize=(6,4))

# Plot each cluster's MI across powers
for cluster, dsub in laser_df.groupby('ClusterID'):
    plt.plot(dsub['LaserPower_mW'], dsub['MI'], color='gray', alpha=0.4)

# Compute population mean ± SEM
summary = laser_df.groupby('LaserPower_mW')['MI'].agg(['mean','sem']).reset_index()
plt.errorbar(summary['LaserPower_mW'], summary['mean'], yerr=summary['sem'],
             fmt='o-', color='black', capsize=4, linewidth=2, label='Population mean ± SEM')

plt.axhline(0, color='gray', linestyle='--')
plt.xscale('log')
plt.xlabel('Laser power (mW)')
plt.ylabel('Modulation Index')
plt.title('Single-cell modulation index vs. laser power')
plt.legend()
plt.tight_layout()
plt.show()
import seaborn as sns

plt.figure(figsize=(6,4))
sns.violinplot(data=laser_df, x='LaserPower_mW', y='MI', inner='box', cut=0)
sns.pointplot(data=laser_df, x='LaserPower_mW', y='MI',
              estimator='mean', color='k', markers='o', linestyles='--', errorbar='se')

plt.axhline(0, color='gray', linestyle='--')
plt.xscale('log')
plt.xlabel('Laser power (mW)')
plt.ylabel('Modulation Index')
plt.title('Population distribution of MI across laser powers')
plt.tight_layout()
plt.show()
