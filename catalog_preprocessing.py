import pandas as pd
import re
from io import StringIO
from sentence_transformers import SentenceTransformer
import numpy as np
import torch

# --- 1. PARSING LOGIC ---

def parse_catalog_content(text: str) -> dict:
    """Parses a single 'catalog_content' string to extract structured data."""
    if not isinstance(text, str):
        return {'item_name': '', 'value': None, 'unit': '', 'bullet_points': '', 'description': ''}

    item_name = re.search(r"Item Name: (.*?)\n", text)
    value = re.search(r"Value: (.*?)\n", text)
    unit = re.search(r"Unit: (.*?)\n", text)
    description = re.search(r"Product Description: (.*)", text, re.DOTALL)
    bullets = re.findall(r"Bullet Point \d+: (.*?)\n", text)

    parsed_data = {
        'item_name': item_name.group(1).strip() if item_name else '',
        'value': value.group(1).strip() if value else None,
        'unit': unit.group(1).strip() if unit else '',
        'description': description.group(1).strip().replace(f"Value: {value.group(1).strip() if value else ''}\nUnit: {unit.group(1).strip() if unit else ''}", '').strip() if description else '',
        'bullet_points': ' '.join(bullets).strip() if bullets else ''
    }

    if parsed_data['value']:
        try:
            parsed_data['value'] = float(parsed_data['value'])
        except (ValueError, TypeError):
            parsed_data['value'] = None
            
    return parsed_data

# --- 2. TEXT CLEANING & VECTORIZATION ---

def clean_text(text: str) -> str:
    """Cleans text by making it lowercase, removing punctuation, etc."""
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def vectorize_text(text_series: pd.Series, model: SentenceTransformer) -> list:
    """Vectorizes text using a pre-trained model on GPU if available."""
    cleaned_texts = text_series.fillna('').astype(str).tolist()
    print(f"Vectorizing {len(cleaned_texts)} text entries on device: {model.device}...")
    
    embeddings = model.encode(
        cleaned_texts, 
        show_progress_bar=True,
        convert_to_tensor=True
    )
    
    return embeddings.cpu().numpy().tolist()

# --- 3. MAIN PREPROCESSING FUNCTION ---

def preprocess_catalog(df: pd.DataFrame, model_name: str = 'all-MiniLM-L6-v2') -> pd.DataFrame:
    """Applies the full parsing, cleaning, and vectorization pipeline."""
    if 'catalog_content' not in df.columns:
        raise ValueError("DataFrame must contain a 'catalog_content' column.")

    # Step 1: Parse the raw text column
    print("Step 1: Parsing catalog_content...")
    parsed_data = df['catalog_content'].apply(parse_catalog_content)
    parsed_df = pd.json_normalize(parsed_data)
    df_processed = pd.concat([df.drop(columns=['catalog_content']), parsed_df], axis=1)

    # Step 2: Preprocess the 'unit' column using your exact logic
    print("\nStep 2: Handling categorical 'unit' data with one-hot encoding...")
    if 'unit' in df_processed.columns:
        df_processed['unit'] = df_processed['unit'].fillna('other')
        unit_map = {
            'Ounce': 'ounce',
            'ounce': 'ounce',
            'oz': 'ounce',
            'Fl Oz': 'fl oz',
            'Count': 'count',
        }
        df_processed['unit_cleaned'] = df_processed['unit'].replace(unit_map)

        counts = df_processed['unit_cleaned'].value_counts()
        # In a real scenario, you'd use a higher threshold like 100
        # For this sample, we set it low to demonstrate the logic
        to_replace = counts[counts < 100].index
        df_processed['unit_cleaned'] = df_processed['unit_cleaned'].replace(to_replace, 'other')

        unit_dummies = pd.get_dummies(df_processed['unit_cleaned'], prefix='unit')
        df_processed = pd.concat([df_processed, unit_dummies], axis=1)
        df_processed = df_processed.drop(columns=['unit', 'unit_cleaned'])

    # Step 3: Clean and combine text fields
    print("\nStep 3: Cleaning and smartly combining text fields...")
    text_cols = ['item_name', 'bullet_points', 'description']
    for col in text_cols:
        df_processed[f'clean_{col}'] = df_processed[col].apply(clean_text)
    
    df_processed['combined_text'] = (
        df_processed['clean_item_name'] + ' . ' + 
        df_processed['clean_bullet_points'] + ' . ' + 
        df_processed['clean_description']
    ).str.strip()

    # Step 4: Vectorize text 
    print("\nStep 4: Vectorizing text...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device selected for vectorization: {device}")
    
    vectorizer_model = SentenceTransformer(model_name, device=device)
    
    df_processed['text_vector'] = vectorize_text(df_processed['combined_text'], vectorizer_model)
    
    # Final cleanup
    df_final = df_processed.drop(columns=[f'clean_{col}' for col in text_cols] + ['combined_text'])
    
    return df_final

# --- DEMONSTRATION BLOCK ---

if __name__ == '__main__':
    csv_data = """sample_id,catalog_content,image_link,price
33127,"Item Name: La Victoria Green Taco Sauce Mild, 12 Ounce (Pack of 6)
Value: 72.0
Unit: Fl Oz
",https://m.media-amazon.com/images/I/51mo8htwTHL.jpg,4.89
198967,"Item Name: Salerno Cookies, The Original Butter Cookies, 8 Ounce (Pack of 4)
Bullet Point 1: Original Butter Cookies: Classic butter cookies made with real butter
Value: 32.0
Unit: Ounce
",https://m.media-amazon.com/images/I/71YtriIHAAL.jpg,13.12
55858,"Item Name: Judee's Blue Cheese Powder 11.25 oz
Product Description: Judees Powdered Blue Cheese cheddar cheese powder is an alternative.
Value: 11.25
Unit: Ounce
",https://m.media-amazon.com/images/I/41mu0HAToDL.jpg,30.34
"""
    df_raw = pd.read_csv(StringIO(csv_data))
    
    print("----------- STARTING PREPROCESSING PIPELINE -----------")
    df_final_processed = preprocess_catalog(df_raw)
    
    print("\n----------- FINAL PROCESSED DATAFRAME -----------")
    print("Note the new one-hot encoded 'unit' columns based on your exact logic.")
    print(df_final_processed.head())

