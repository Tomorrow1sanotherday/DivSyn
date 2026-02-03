"""
CLIP Feature Extractor for image representation learning.

Provides utilities to extract visual and text features using CLIP models
for downstream classification tasks.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


def pil_collate_fn(batch: List[Tuple]) -> Tuple[List[Image.Image], torch.Tensor, List[str]]:
    """
    Custom collate function that keeps PIL images as a list.
    
    Args:
        batch: List of (image, label, label_name) tuples
    
    Returns:
        Tuple of (images_list, labels_tensor, label_names_list)
    """
    images = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch])
    label_names = [item[2] for item in batch]
    return images, labels, label_names


class CLIPFeatureExtractor:
    """
    CLIP-based feature extractor for images and text.
    
    Supports:
    - Batch extraction of image features
    - Dataset-level feature extraction with caching
    - Text feature extraction for zero-shot classification
    """
    
    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14",
        device: Optional[str] = None
    ):
        """
        Initialize CLIP feature extractor.
        
        Args:
            model_name: HuggingFace model identifier for CLIP
            device: Device to use ('cuda' or 'cpu'). Auto-detected if None.
        """
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading CLIP model: {model_name}")
        print(f"Using device: {self.device}")
        
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        
        # Feature dimension depends on model
        self._feature_dim = self.model.config.projection_dim
        print(f"Feature dimension: {self._feature_dim}")
    
    @property
    def feature_dim(self) -> int:
        """Return the feature dimension of the model."""
        return self._feature_dim
    
    @torch.no_grad()
    def extract_image_features(self, images: List[Image.Image]) -> np.ndarray:
        """
        Extract features from a batch of PIL images.
        
        Args:
            images: List of PIL Images
        
        Returns:
            numpy array of shape (N, feature_dim)
        """
        inputs = self.processor(images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        features = self.model.get_image_features(**inputs)
        return features.cpu().numpy()
    
    @torch.no_grad()
    def extract_text_features(
        self,
        texts: List[str],
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Extract features from a list of text prompts.
        
        Args:
            texts: List of text strings
            normalize: Whether to L2-normalize features
        
        Returns:
            Tensor of shape (N, feature_dim)
        """
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        features = self.model.get_text_features(**inputs)
        
        if normalize:
            features = features / features.norm(dim=-1, keepdim=True)
        
        return features
    
    def extract_dataset_features(
        self,
        dataset: Dataset,
        batch_size: int = 32,
        save_path: Optional[str] = None,
        num_workers: int = 4
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Extract features from an entire dataset.
        
        Args:
            dataset: Dataset returning (image, label, label_name) tuples
            batch_size: Batch size for extraction
            save_path: Optional path to save extracted features
            num_workers: Number of data loading workers
        
        Returns:
            Tuple of (features, labels, label_names)
        """
        # Check for cached features
        if save_path and os.path.exists(save_path):
            print(f"Loading cached features from {save_path}")
            data = np.load(save_path, allow_pickle=True)
            return data['features'], data['labels'], list(data['label_names'])
        
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=pil_collate_fn
        )
        
        all_features = []
        all_labels = []
        all_label_names = []
        
        print(f"Extracting features from {len(dataset)} samples...")
        
        for batch_images, batch_labels, batch_label_names in tqdm(dataloader):
            features = self.extract_image_features(batch_images)
            
            all_features.append(features)
            all_labels.extend(batch_labels.numpy())
            all_label_names.extend(batch_label_names)
        
        all_features = np.vstack(all_features)
        all_labels = np.array(all_labels)
        
        print(f"Extracted features shape: {all_features.shape}")
        
        # Save features if path provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.savez(
                save_path,
                features=all_features,
                labels=all_labels,
                label_names=all_label_names
            )
            print(f"Features saved to {save_path}")
        
        return all_features, all_labels, all_label_names

