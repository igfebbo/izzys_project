from pptx import Presentation
from pptx.util import Inches
import os

# Path to folder containing PNGs
img_folder = '/mnt/multiverse/homes/izzy/data/if35/day_1/analysis_recording_7/'
output_pptx = '/mnt/multiverse/homes/izzy/data/if35/day_1/analysis_recording_7/rec7_rasters_PSTH.pptx'

# Create a new presentation
prs = Presentation()

# Define image display size (adjust as needed)
img_width = Inches(9)  # Standard slide width is 10 inches
img_height = Inches(6.75)  # Standard slide height is 7.5 inches

# Loop through all PNGs in the folder
for img_name in sorted(os.listdir(img_folder)):
    if img_name.lower().endswith('.png'):
        slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank slide
        img_path = os.path.join(img_folder, img_name)
        slide.shapes.add_picture(img_path, Inches(0.5), Inches(0.5), width=img_width)

# Save the presentation
prs.save(output_pptx)
print(f"Presentation saved to: {output_pptx}")
