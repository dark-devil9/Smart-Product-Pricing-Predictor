import torch
import torch.nn as nn
from torch.utils.data import Dataset
import numpy as np

# --- 1. Custom PyTorch Dataset ---
class ProductDataset(Dataset):
    """
    Custom Dataset for loading product data with text, image, and tabular features.
    """
    def __init__(self, df, text_vector_col, image_vector_col, tabular_cols, target_col):
        self.text_vectors = torch.tensor(np.stack(df[text_vector_col].values), dtype=torch.float32)
        self.image_vectors = torch.tensor(np.stack(df[image_vector_col].values), dtype=torch.float32)
        self.tabular_features = torch.tensor(df[tabular_cols].values, dtype=torch.float32)
        self.targets = torch.tensor(df[target_col].values, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return {
            'text': self.text_vectors[idx],
            'image': self.image_vectors[idx],
            'tabular': self.tabular_features[idx],
            'target': self.targets[idx]
        }

# --- 2. The Multimodal Neural Network Architecture (With Output Activation) ---
class MultimodalPricePredictor(nn.Module):
    """
    A simpler, more robust neural network to combat overfitting.
    """
    def __init__(self, text_dim, image_dim, tabular_dim, dropout=0.4):
        super(MultimodalPricePredictor, self).__init__()

        # Branch for Text Embeddings (Smaller)
        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64)
        )

        # Branch for Image Embeddings (Smaller)
        self.image_branch = nn.Sequential(
            nn.Linear(image_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64)
        )

        # Branch for Tabular Data (Smaller)
        self.tabular_branch = nn.Sequential(
            nn.Linear(tabular_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32)
        )
        
        # Combined layers (Regression Head)
        combined_dim = 64 + 64 + 32 # 160
        self.regression_head = nn.Sequential(
            nn.Linear(combined_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            # THE FIX: Add a ReLU to ensure the output is non-negative
            # This prevents numerical explosion when reversing the log transform.
            nn.ReLU() 
        )

    def forward(self, text, image, tabular):
        text_features = self.text_branch(text)
        image_features = self.image_branch(image)
        tabular_features = self.tabular_branch(tabular)

        combined_features = torch.cat([text_features, image_features, tabular_features], dim=1)

        prediction = self.regression_head(combined_features)
        
        return prediction

