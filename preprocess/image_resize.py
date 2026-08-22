import os
from PIL import Image

# --- Configuration ---
# INPUT_DIR = 'mmau/Images_create_screenshot/new/'  # Change to your folder
# OUTPUT_DIR = 'mmau/Images_resized/new/'    # Where to save
INPUT_DIR = "mmau/Images_resized/new"
OUTPUT_DIR = "mmau/Images_resized/resized"
IMAGE_SIZE = (512, 512)
EXTENSIONS = ('.png')


if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

for filename in os.listdir(INPUT_DIR):
    if filename.lower().endswith(EXTENSIONS):
        try:
            img_path = os.path.join(INPUT_DIR, filename)
            with Image.open(img_path) as img:
                # Resize image (note: may stretch if not 1:1 aspect ratio)
                # Use Image.Resampling.LANCZOS for high-quality downscaling
                resized_img = img.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
                
                # Save processed image
                save_path = os.path.join(OUTPUT_DIR, f"512_{filename}")
                resized_img.save(save_path)
                print(f"Resized: {filename}")
        except Exception as e:
            print(f"Error processing {filename}: {e}")

print("Processing complete.")