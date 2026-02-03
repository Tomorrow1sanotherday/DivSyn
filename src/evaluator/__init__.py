"""
Evaluator module for synthetic data evaluation.

Provides CLIP-based evaluation pipeline including:
- Zero-shot classification
- Feature extraction and classifier training
- Results management
"""

from .feature_extractor import CLIPFeatureExtractor
from .clip_evaluator import CLIPClassifierTrainer, CLIPZeroShotEvaluator
from .data_loader import SyntheticDataset, RealDataset
from .results_manager import EvaluationResultsManager

__all__ = [
    'CLIPFeatureExtractor',
    'CLIPClassifierTrainer',
    'CLIPZeroShotEvaluator',
    'SyntheticDataset',
    'RealDataset',
    'EvaluationResultsManager',
]

