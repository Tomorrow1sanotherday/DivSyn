"""
Dataset loaders for synthetic and real image data.

Provides unified interfaces for loading:
- Synthetic data from JSON index files
- Real data from HuggingFace datasets
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Optional, Tuple, List, Any

import numpy as np
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset


class SyntheticDataset(Dataset):
    """
    Dataset for synthetic images generated from scene graphs.
    
    Loads images based on a JSON index file containing metadata
    including image paths, labels, and scene graph information.
    """
    
    def __init__(
        self,
        index_json_path: str,
        transform: Optional[Any] = None,
        max_samples: Optional[int] = None,
        random_state: int = 42
    ):
        """
        Initialize synthetic dataset.
        
        Args:
            index_json_path: Path to the synthetic data index JSON file
            transform: Optional transform to apply to images
            max_samples: Maximum number of samples to use (None = use all).
                        Samples are drawn uniformly from each class.
            random_state: Random seed for reproducibility when sampling
        """
        self.index_path = Path(index_json_path)
        self.transform = transform
        
        with open(self.index_path, 'r') as f:
            data = json.load(f)
        
        self.metadata = {
            'dataset': data.get('dataset', 'unknown'),
            'total': data.get('total', 0),
            'image_dir': data.get('image_dir', '')
        }
        
        all_samples = data['results']
        self.samples = self._sample_uniformly(all_samples, max_samples, random_state)
        self.label_names = self._build_label_mapping()
    
    def _sample_uniformly(
        self,
        samples: List[dict],
        max_samples: Optional[int],
        random_state: int
    ) -> List[dict]:
        """Sample uniformly from each class if max_samples is specified."""
        if max_samples is None or max_samples >= len(samples):
            return samples
        
        np.random.seed(random_state)
        
        # Group samples by class
        class_samples = defaultdict(list)
        for sample in samples:
            class_samples[sample['label']].append(sample)
        
        num_classes = len(class_samples)
        samples_per_class = max_samples // num_classes
        remainder = max_samples % num_classes
        
        # Sample from each class
        selected = []
        for i, label in enumerate(sorted(class_samples.keys())):
            pool = class_samples[label]
            n_to_sample = samples_per_class + (1 if i < remainder else 0)
            n_to_sample = min(n_to_sample, len(pool))
            
            if n_to_sample < len(pool):
                indices = np.random.choice(len(pool), n_to_sample, replace=False)
                selected.extend([pool[idx] for idx in indices])
            else:
                selected.extend(pool)
        
        print(f"Sampled {len(selected)} samples uniformly from {num_classes} classes "
              f"(~{samples_per_class} per class)")
        return selected
    
    def _build_label_mapping(self) -> dict:
        """Build mapping from label index to label name."""
        mapping = {}
        for sample in self.samples:
            mapping[sample['label']] = sample['label_name']
        return mapping
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[Image.Image, int, str]:
        """
        Get a sample.
        
        Returns:
            Tuple of (image, label, label_name)
            - image: PIL Image or transformed tensor
            - label: Integer class label
            - label_name: String class name
        """
        sample = self.samples[idx]
        
        image = Image.open(sample['image_path']).convert('RGB')
        label = sample['label']
        label_name = sample['label_name']
        
        if self.transform:
            image = self.transform(image)
        
        return image, label, label_name
    
    def get_num_classes(self) -> int:
        """Return the number of unique classes."""
        return len(self.label_names)
    
    def get_class_names(self) -> List[str]:
        """Return list of class names sorted by label index."""
        max_label = max(self.label_names.keys())
        return [self.label_names.get(i, f"class_{i}") for i in range(max_label + 1)]


class RealDataset(Dataset):
    """
    Dataset wrapper for real images from HuggingFace datasets.
    
    Provides a consistent interface matching SyntheticDataset.
    """
    
    def __init__(
        self,
        split: str = 'train',
        transform: Optional[Any] = None,
        dataset_path: Optional[str] = None
    ):
        """
        Initialize real dataset.
        
        Args:
            split: Dataset split ('train' or 'test')
            transform: Optional transform to apply to images
            dataset_path: Path to HuggingFace dataset cache
        """
        if dataset_path is None:
            dataset_path = '/mnt/sda/runhaofu/huggingface_cache/efekankavalci___cub_200_2011'
        
        self.dataset = load_dataset(dataset_path, split=split)
        self.transform = transform
        self.split = split
        self._label_names = self.dataset.features["label"].names
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[Image.Image, int, str]:
        """
        Get a sample.
        
        Returns:
            Tuple of (image, label, label_name)
        """
        item = self.dataset[idx]
        image = item["image"].convert('RGB')
        label = item['label']
        
        # Parse label name (format: "001.Black_footed_Albatross" -> "Black_footed_Albatross")
        label_name = self._label_names[label].split(".")[-1]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label, label_name
    
    def get_num_classes(self) -> int:
        """Return the number of unique classes."""
        return len(self._label_names)
    
    def get_class_names(self) -> List[str]:
        """Return list of class names sorted by label index."""
        return [name.split(".")[-1] for name in self._label_names]

