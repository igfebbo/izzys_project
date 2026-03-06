import matplotlib.pyplot as plt

# Configure fonts for a mature, academic look (Times New Roman style)
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 
})

# Set up the figure
fig = plt.figure(figsize=(10, 3), facecolor='white')
ax = fig.add_subplot(111)

# Render the MI equation
# MI = | (Resp - Base) / (Resp + Base) |
equation = r'$MI = \left| \frac{\bar{f}_{Response} - \bar{f}_{Baseline}}{\bar{f}_{Response} + \bar{f}_{Baseline}} \right|$'

ax.text(0.5, 0.5, equation, 
        fontsize=50, 
        ha='center', 
        va='center', 
        color='#3D4B64') 

ax.axis('off')

output_path = "/home/izzy/data/results_plots/MI_Equation_White.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"MI Equation image saved to {output_path}")
