import matplotlib.pyplot as plt

# Configure fonts for a mature, academic look (Times New Roman style)
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', # STIX fonts are modeled after Times
})

# Set up the figure with a white background
fig = plt.figure(figsize=(10, 3), facecolor='white')
ax = fig.add_subplot(111)

# Render the TSI equation using LaTeX formatting
# We use a raw string for the LaTeX expression
equation = r'$TSI = \frac{\bar{f}_{Rough} - \bar{f}_{Smooth}}{|\bar{f}_{Rough}| + |\bar{f}_{Smooth}|}$'

ax.text(0.5, 0.5, equation, 
        fontsize=50, 
        ha='center', 
        va='center', 
        color='#3D4B64') # Softened Navy/Charcoal

# Remove axes
ax.axis('off')

# Save as PNG with white background and tight bounding box
output_path = "/home/izzy/data/results_plots/TSI_Equation_White.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"Equation image saved to {output_path}")
