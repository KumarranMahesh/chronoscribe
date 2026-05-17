import torch
import os
import numpy as np
from PIL import Image
from tqdm import tqdm
from dante_loader import DanteMSIDataset
from model import ChronoScribeUNet

# --- CONFIGURATION ---
DATA_ROOT = r"C:\Dante Palimpsest for Kumarran"
MODEL_PATH = r"checkpoints/separation_best.pth"  
OUTPUT_DIR = "batch_results_all_folios"
IMG_SIZE = (512, 512) 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def export_jpeg(img_array, filename):
    """Save normalized numpy array as high-quality JPEG"""
    if img_array.max() > 1.0:
        img_array = img_array / 65535.0
    img_array = np.clip(img_array, 0, 1)
    img_uint8 = (img_array * 255).astype(np.uint8)
    img = Image.fromarray(img_uint8)
    img.save(filename, quality=95)

def run_batch_processing():
    print(f"--- Starting Batch Processing on {DEVICE} ---")
    
    # 1. Setup Model
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file '{MODEL_PATH}' not found!")
        return

    print(f"Loading Model from {MODEL_PATH}...")
    model = ChronoScribeUNet(n_spectral_bands=39, n_output_channels=1).to(DEVICE)
    
    try:
        # --- THE FIX IS HERE ---
        # Load the file first
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        
        # Check if it is a dictionary containing the model state
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            print("Detected full checkpoint. Extracting weights...")
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # Fallback for files that are just weights
            model.load_state_dict(checkpoint)
            
    except Exception as e:
        print(f"CRITICAL ERROR loading model: {e}")
        return

    model.eval()
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 2. Find all Folio Folders
    all_items = os.listdir(DATA_ROOT)
    folio_folders = [f for f in all_items if os.path.isdir(os.path.join(DATA_ROOT, f)) and "Dante" in f]
    
    print(f"Found {len(folio_folders)} potential folios.")
    
    # 3. Process Loop
    for folio_name in tqdm(folio_folders, desc="Processing Folios"):
        try:
            dataset = DanteMSIDataset(DATA_ROOT, folio_name, img_size=IMG_SIZE)
            
            if len(dataset.band_files) < 30:
                continue
                
            cube = dataset.load_cube().unsqueeze(0).to(DEVICE) 
            
            with torch.no_grad():
                prediction = model(cube)
                
            pred_np = prediction.squeeze().cpu().numpy()
            save_name = os.path.join(OUTPUT_DIR, f"{folio_name}_AI_Separation.jpg")
            export_jpeg(pred_np, save_name)
            
        except Exception as e:
            print(f"Failed to process {folio_name}: {e}")

    print(f"\n--- Batch Complete! Check the '{OUTPUT_DIR}' folder. ---")

if __name__ == "__main__":
    run_batch_processing()