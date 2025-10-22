import pandas as pd
import os
import sys
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer
from PIL import Image
import numpy as np
from tqdm import tqdm
from io import StringIO
import utils # Direct import, assuming utils.py is in the same folder

def preprocess_images(df: pd.DataFrame, download_folder: str) -> pd.DataFrame:
    """
    Downloads images using utils.py, handles missing ones, and generates CLIP embeddings.

    Args:
        df (pd.DataFrame): DataFrame containing an 'image_link' column.
        download_folder (str): Path to the folder where images will be saved.

    Returns:
        pd.DataFrame: The original DataFrame with a new 'image_vector' column.
    """
    # --- Step 1: Download images using your utility ---
    print("\nStep 1: Downloading images using utils.py...")
    image_links = df['image_link'].dropna().unique().tolist()
    # Call the function directly from the imported module
    utils.download_images(image_links, download_folder)
    print("Image download process complete.")

    # --- Step 2: Prepare for embedding generation ---
    print("\nStep 2: Generating CLIP embeddings...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    clip_model = SentenceTransformer('clip-ViT-B-32', device=device)
    embedding_dim = clip_model.get_sentence_embedding_dimension()

    # Create a placeholder vector for missing or corrupt images
    missing_image_vector = np.zeros(embedding_dim, dtype=np.float32)
    
    # --- Step 3: Create local image paths and generate embeddings ---
    image_vectors = []
    
    for link in tqdm(df['image_link'], desc="Processing images"):
        if not isinstance(link, str):
            image_vectors.append(missing_image_vector)
            continue

        filename = Path(link).name
        local_path = os.path.join(download_folder, filename)

        if os.path.exists(local_path):
            try:
                # Open the image and convert to RGB (important for consistency)
                image = Image.open(local_path).convert("RGB")
                # Generate embedding
                embedding = clip_model.encode([image], convert_to_numpy=True, show_progress_bar=False)
                image_vectors.append(embedding[0])
            except Exception as e:
                # Handle cases where the file is corrupt or not a valid image
                print(f"Warning: Could not process image at {local_path}. Using placeholder. Error: {e}")
                image_vectors.append(missing_image_vector)
        else:
            # Handle cases where the image failed to download
            image_vectors.append(missing_image_vector)
            
    df['image_vector'] = image_vectors
    print("\nImage embedding generation complete.")
    return df

# --- DEMONTRATION BLOCK ---
if __name__ == '__main__':
    # 1. Create a dummy utils.py in the same folder for demonstration
    utils_filepath = './utils.py'
    with open(utils_filepath, 'w') as f:
        f.write("""
import os
from pathlib import Path
import urllib.request
from tqdm import tqdm
from functools import partial
import multiprocessing

def download_image(image_link, savefolder):
    if isinstance(image_link, str):
        filename = Path(image_link).name
        image_save_path = os.path.join(savefolder, filename)
        if not os.path.exists(image_save_path):
            try:
                urllib.request.urlretrieve(image_link, image_save_path)
            except Exception:
                pass # Silently fail for the demo
    return

def download_images(image_links, download_folder):
    if not os.path.exists(download_folder):
        os.makedirs(download_folder)
    download_image_partial = partial(download_image, savefolder=download_folder)
    # Using a smaller pool size for the demo to avoid resource issues
    with multiprocessing.Pool(4) as pool:
        for _ in tqdm(pool.imap(download_image_partial, image_links), total=len(image_links), desc="Downloading"):
            pass
        pool.close()
        pool.join()
""")
    print(f"Created dummy utils.py at: {utils_filepath}")

    # 2. Create a sample DataFrame
    csv_data = """sample_id,image_link
101,https://m.media-amazon.com/images/I/51mo8htwTHL.jpg
102,https://this-is-a-bad-link.com/image.jpg
103,https://placehold.co/600x400/EEE/31343C.png
104,
"""
    df_raw = pd.read_csv(StringIO(csv_data))
    
    # 3. Define path for downloaded images
    image_download_folder = './downloaded_images'

    # 4. Run the preprocessing pipeline
    df_processed = preprocess_images(
        df=df_raw, 
        download_folder=image_download_folder
    )
    
    # 5. Display results
    print("\n----------- FINAL PROCESSED DATAFRAME -----------")
    print(df_processed.head())
    
    print("\n----------- DETAILS OF THE FIRST VECTOR -----------")
    first_vector = df_processed.iloc[0]['image_vector']
    missing_vector_example = df_processed.iloc[1]['image_vector']
    
    print(f"Vector Type: {type(first_vector)}")
    print(f"Vector Length: {len(first_vector)}")
    print(f"Vector for missing image is all zeros: {np.all(missing_vector_example == 0)}")

