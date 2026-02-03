#!/usr/bin/env python3
"""
Synthetic Data Evaluation Pipeline

Evaluates synthetic data quality by comparing:
1. CLIP Zero-Shot classification (baseline, no training)
2. CLIP + Logistic Regression trained on synthetic data
3. CLIP + Logistic Regression trained on real data (fair comparison)
4. CLIP + Logistic Regression trained on synthetic + real data

Usage:
    python evaluate_synthetic.py --syn_index path/to/syn_train_index.json
    python evaluate_synthetic.py --syn_index data/cub2011/syn_train_index_20260101_020809.json
    python evaluate_synthetic.py --syn_index data/cub2011/syn_train_index.json --n_per_class 5
    python evaluate_synthetic.py --syn_index data/cub2011/syn_train_index.json --syn_samples 600

Arguments:
    --syn_index         Path to synthetic data index JSON file (required)
    --n_per_class       Number of real samples per class for fair comparison (default: 3)
    --syn_samples       Limit synthetic samples (default: all)
    --batch_size        Batch size for feature extraction (default: 32)
    --no_zero_shot      Skip zero-shot evaluation
    --results_dir       Directory to save results (default: ./results)
    --detailed_results  Save per-sample predictions (true vs pred class) for analysis
"""

import sys
import os

# Get project root (script is in script/evaluate/, so go up two levels)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import argparse
import csv
import yaml
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score

from src.evaluator import (
    CLIPFeatureExtractor,
    CLIPClassifierTrainer,
    CLIPZeroShotEvaluator,
    SyntheticDataset,
    RealDataset,
    EvaluationResultsManager,
)


def load_config(config_path: str = 'config/config.yaml') -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate synthetic data quality using CLIP',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Required arguments
    parser.add_argument(
        '-s',
        '--syn_index',
        type=str,
        required=True,
        help='Path to synthetic data index JSON file'
    )
    
    # Training parameters
    parser.add_argument(
        '--n_per_class',
        type=int,
        default=3,
        help='Number of real samples per class for fair comparison (default: 3)'
    )
    parser.add_argument(
        '--syn_samples',
        type=int,
        default=None,
        help='Maximum number of synthetic samples to use (default: all)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for feature extraction (default: 32)'
    )
    
    # Evaluation options
    parser.add_argument(
        '--no_zero_shot',
        action='store_true',
        help='Skip CLIP zero-shot evaluation'
    )
    
    # Output options
    parser.add_argument(
        '--results_dir',
        type=str,
        default='./results',
        help='Directory to save results (default: ./results)'
    )
    parser.add_argument(
        '--features_dir',
        type=str,
        default='./features',
        help='Directory to cache extracted features (default: ./features)'
    )
    parser.add_argument(
        '--detailed_results',
        action='store_true',
        help='Save per-sample predictions (true vs pred class) to CSV for confusion analysis'
    )
    
    # Other options
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )
    
    return parser.parse_args()


class SyntheticDataEvaluator:
    """
    Main evaluator class for synthetic data quality assessment.
    
    Orchestrates the entire evaluation pipeline:
    1. Load datasets (synthetic and real)
    2. Extract CLIP features
    3. Run evaluation experiments
    4. Report and save results
    """
    
    def __init__(
        self,
        config: dict,
        syn_index_path: str,
        n_per_class: int = 3,
        syn_samples: int = None,
        batch_size: int = 32,
        results_dir: str = './results',
        features_dir: str = './features',
        seed: int = 42,
        detailed_results: bool = False
    ):
        """
        Initialize evaluator.
        
        Args:
            config: Configuration dictionary
            syn_index_path: Path to synthetic data index JSON
            n_per_class: Number of real samples per class for fair comparison
            syn_samples: Maximum synthetic samples (None = all)
            batch_size: Batch size for processing
            results_dir: Directory for results
            features_dir: Directory for cached features
            seed: Random seed
            detailed_results: If True, save per-sample predictions to CSV for analysis
        """
        self.config = config
        self.syn_index_path = syn_index_path
        self.n_per_class = n_per_class
        self.syn_samples = syn_samples
        self.batch_size = batch_size
        self.seed = seed
        self.detailed_results = detailed_results
        
        # Create timestamped subdirectory for this run
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(results_dir) / timestamp
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize paths (both in the same subdirectory)
        self.features_dir = self.run_dir / "features"
        self.features_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize results manager (results also in the same subdirectory)
        self.results = EvaluationResultsManager(results_dir=str(self.run_dir))
        
        # Fixed path for test features (shared across runs)
        self.test_features_path = Path("/mnt/sda/runhaofu/CopulaSyn_v2/data/cub2011/features/real_test_features.npz")
        
        # Components (initialized lazily)
        self._extractor = None
        self._datasets = {}
        self._features = {}
    
    @property
    def extractor(self) -> CLIPFeatureExtractor:
        """Lazy initialization of CLIP feature extractor."""
        if self._extractor is None:
            model_name = self.config['model']['vision_encoder']
            self._extractor = CLIPFeatureExtractor(model_name=model_name)
        return self._extractor
    
    def load_datasets(self) -> None:
        """Load all required datasets."""
        print("\n" + "=" * 60)
        print("Loading Datasets")
        print("=" * 60)
        
        # Synthetic dataset
        print(f"\nLoading synthetic data from: {self.syn_index_path}")
        self._datasets['syn_train'] = SyntheticDataset(
            index_json_path=self.syn_index_path,
            transform=None,
            max_samples=self.syn_samples,
            random_state=self.seed
        )
        print(f"Synthetic training samples: {len(self._datasets['syn_train'])}")
        
        # Real test dataset (for evaluation)
        dataset_path = self.config['dataset']['path']
        
        print(f"\nLoading real test data from: {dataset_path}")
        self._datasets['real_test'] = RealDataset(
            split='test',
            transform=None,
            dataset_path=dataset_path
        )
        print(f"Real test samples: {len(self._datasets['real_test'])}")
    
    def extract_features(self) -> None:
        """Extract CLIP features from all datasets."""
        print("\n" + "=" * 60)
        print("Extracting CLIP Features")
        print("=" * 60)
        
        # Synthetic features
        print("\n[Synthetic Training Data]")
        syn_path = self.features_dir / "syn_train_features.npz"
        syn_features, syn_labels, _ = self.extractor.extract_dataset_features(
            self._datasets['syn_train'],
            batch_size=self.batch_size,
            save_path=str(syn_path)
        )
        self._features['syn_train'] = (syn_features, syn_labels)
        
        # Real test features - load from fixed path
        print("\n[Real Test Data]")
        print(f"Loading test features from: {self.test_features_path}")
        if not self.test_features_path.exists():
            print(f"Warning: Test features file not found at {self.test_features_path}")
            print("Extracting test features from dataset...")
            test_path = self.features_dir / "real_test_features.npz"
            test_features, test_labels, _ = self.extractor.extract_dataset_features(
                self._datasets['real_test'],
                batch_size=self.batch_size,
                save_path=str(test_path)
            )
        else:
            # Load from fixed path
            data = np.load(self.test_features_path, allow_pickle=True)
            test_features = data['features']
            test_labels = data['labels']
            print(f"Loaded test features: {test_features.shape}, labels: {test_labels.shape}")
        
        self._features['real_test'] = (test_features, test_labels)
    
    def run_zero_shot(self) -> float:
        """Run CLIP zero-shot evaluation."""
        print("\n" + "=" * 60)
        print("CLIP Zero-Shot Evaluation")
        print("=" * 60)
        
        evaluator = CLIPZeroShotEvaluator(self.extractor)
        accuracy, eval_results = evaluator.evaluate(
            self._datasets['real_test'],
            batch_size=self.batch_size
        )
        
        print(f"\n*** Zero-Shot Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%) ***")
        
        # Get class names mapping
        class_names_mapping = self._get_class_names_mapping()
        
        # Calculate per-class accuracy with class names
        per_class_acc = self._calculate_per_class_accuracy(
            eval_results['predictions'],
            eval_results['labels'],
            class_names=class_names_mapping
        )
        
        self.results.add_result(
            name="CLIP Zero-Shot (no training)",
            accuracy=accuracy,
            num_train_samples=0,
            num_test_samples=len(self._datasets['real_test']),
            per_class_accuracy=per_class_acc
        )
        
        if self.detailed_results:
            self._save_detailed_predictions(
                eval_results['predictions'],
                eval_results['labels'],
                class_names_mapping,
                experiment_name="CLIP Zero-Shot",
                filename_prefix="detailed_predictions_zero_shot"
            )
        
        return accuracy
    
    def _calculate_per_class_accuracy(
        self, 
        predictions: np.ndarray, 
        labels: np.ndarray,
        class_names: dict = None
    ) -> dict:
        """
        Calculate accuracy for each class.
        
        Args:
            predictions: Predicted labels
            labels: Ground truth labels
            class_names: Dictionary mapping class_id to class_name (optional)
            
        Returns:
            Dictionary mapping class_id to dict with 'accuracy' and 'name' keys
        """
        per_class_acc = {}
        unique_classes = np.unique(labels)
        
        for class_id in unique_classes:
            class_mask = labels == class_id
            if np.sum(class_mask) > 0:
                class_predictions = predictions[class_mask]
                class_labels = labels[class_mask]
                class_acc = accuracy_score(class_labels, class_predictions)
                
                class_info = {
                    'accuracy': float(class_acc),
                    'name': class_names.get(int(class_id), f"class_{int(class_id)}") if class_names else f"class_{int(class_id)}"
                }
                per_class_acc[int(class_id)] = class_info
        
        return per_class_acc
    
    def _get_class_names_mapping(self) -> dict:
        """
        Get mapping from class_id to class_name from test dataset.
        
        Returns:
            Dictionary mapping class_id to class_name
        """
        test_dataset = self._datasets['real_test']
        if hasattr(test_dataset, 'get_class_names'):
            class_names_list = test_dataset.get_class_names()
            return {i: name for i, name in enumerate(class_names_list)}
        else:
            # Fallback: collect from dataset samples
            label_to_name = {}
            for i in range(min(len(test_dataset), 1000)):  # Sample to avoid loading all
                _, label, label_name = test_dataset[i]
                if isinstance(label, (int, np.integer)):
                    label = int(label)
                if label not in label_to_name:
                    label_to_name[label] = label_name
            return label_to_name

    def _save_detailed_predictions(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        class_names_mapping: dict,
        experiment_name: str,
        filename_prefix: str
    ) -> None:
        """
        Save per-sample predictions to CSV and print confused class pairs.
        
        Args:
            predictions: Predicted labels
            labels: Ground truth labels
            class_names_mapping: class_id -> class_name
            experiment_name: e.g. "Synthetic Only"
            filename_prefix: e.g. "detailed_predictions_synthetic_only"
        """
        csv_path = self.run_dir / f"{filename_prefix}.csv"
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'sample_idx', 'true_label', 'true_class_name',
                'pred_label', 'pred_class_name', 'correct'
            ])
            for i in range(len(labels)):
                true_id = int(labels[i])
                pred_id = int(predictions[i])
                true_name = class_names_mapping.get(true_id, f"class_{true_id}")
                pred_name = class_names_mapping.get(pred_id, f"class_{pred_id}")
                writer.writerow([
                    i, true_id, true_name, pred_id, pred_name,
                    'yes' if true_id == pred_id else 'no'
                ])
        print(f"\n[Detailed] Per-sample predictions saved to: {csv_path}")

        # Count confusions: (true_class, pred_class) -> count
        confusion_pairs = defaultdict(int)
        for true_id, pred_id in zip(labels, predictions):
            true_id, pred_id = int(true_id), int(pred_id)
            if true_id != pred_id:
                confusion_pairs[(true_id, pred_id)] += 1

        if not confusion_pairs:
            print(f"[Detailed] No misclassifications in {experiment_name}.")
            return

        # Sort by count descending and show top confused pairs
        sorted_pairs = sorted(
            confusion_pairs.items(),
            key=lambda x: -x[1]
        )
        top_n = min(20, len(sorted_pairs))
        print(f"\n[Detailed] Top {top_n} confused (true -> pred) in {experiment_name}:")
        for (true_id, pred_id), count in sorted_pairs[:top_n]:
            true_name = class_names_mapping.get(true_id, f"class_{true_id}")
            pred_name = class_names_mapping.get(pred_id, f"class_{pred_id}")
            print(f"  {true_name} -> {pred_name}: {count} 次")
    
    def run_classifier_experiments(self) -> dict:
        """Run classifier training experiments (Synthetic Only)."""
        print("\n" + "=" * 60)
        print("CLIP + Logistic Regression Experiments")
        print("=" * 60)
        
        syn_features, syn_labels = self._features['syn_train']
        test_features, test_labels = self._features['real_test']
        
        # Get class names mapping
        class_names_mapping = self._get_class_names_mapping()
        
        max_iter = self.config['training']['max_iter']
        results = {}
        
        # Experiment: Synthetic Only
        print("\n" + "-" * 40)
        print("Training on SYNTHETIC data only")
        print("-" * 40)
        
        # 推理时只允许 0~199：若模型输出 rubbish(200)，取 0~199 中概率最大的类
        eval_class_indices = np.unique(test_labels)
        trainer = CLIPClassifierTrainer(
            max_iter=max_iter,
            random_state=self.seed,
            verbose=1,
            eval_class_indices=eval_class_indices,
        )
        accuracy, eval_results = trainer.train_and_evaluate(
            syn_features, syn_labels, test_features, test_labels
        )
        results['synthetic_only'] = accuracy
        print(f"*** Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%) ***")
        
        # Calculate per-class accuracy with class names
        per_class_acc = self._calculate_per_class_accuracy(
            eval_results['predictions'], 
            eval_results['labels'],
            class_names=class_names_mapping
        )
        
        self.results.add_result(
            name="Synthetic Only",
            accuracy=accuracy,
            num_train_samples=len(syn_labels),
            num_test_samples=len(test_labels),
            per_class_accuracy=per_class_acc
        )
        
        if self.detailed_results:
            self._save_detailed_predictions(
                eval_results['predictions'],
                eval_results['labels'],
                class_names_mapping,
                experiment_name="Synthetic Only (trained model)",
                filename_prefix="detailed_predictions_synthetic_only"
            )
        
        return results
    
    def run(self, skip_zero_shot: bool = False) -> None:
        """
        Run the complete evaluation pipeline.
        
        Args:
            skip_zero_shot: Whether to skip zero-shot evaluation
        """
        # Print run directory information
        print("\n" + "=" * 70)
        print(f"Run Directory: {self.run_dir}")
        print(f"  Features will be saved to: {self.features_dir}")
        print(f"  Results will be saved to: {self.run_dir}")
        print("=" * 70)
        
        # Set metadata
        self.results.set_metadata(
            model=self.config['model']['vision_encoder'],
            syn_index=self.syn_index_path,
            n_per_class=self.n_per_class,
            syn_samples=self.syn_samples or 'all',
            seed=self.seed,
            run_dir=str(self.run_dir)
        )
        
        # Load datasets
        self.load_datasets()
        
        # Extract features
        self.extract_features()
        
        # Run zero-shot
        if not skip_zero_shot:
            self.run_zero_shot()
        
        # Run classifier experiments
        self.run_classifier_experiments()
        
        # Print and save results
        self.results.print_summary()
        self.results.save_results(filename_prefix="clip_eval")


def main():
    """Main entry point."""
    args = parse_args()
    
    # Print header
    print("=" * 70)
    print("Synthetic Data Evaluation Pipeline")
    print("=" * 70)
    print(f"Working directory: {os.getcwd()}")
    print(f"\nConfiguration:")
    print(f"  Synthetic index: {args.syn_index}")
    print(f"  Samples per class: {args.n_per_class}")
    print(f"  Synthetic samples: {args.syn_samples or 'all'}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Random seed: {args.seed}")
    print(f"  Detailed results (per-sample): {args.detailed_results}")
    
    # Load config
    config = load_config()
    
    # Verify synthetic index exists
    if not os.path.exists(args.syn_index):
        sys.exit(f"Error: Synthetic index file not found: {args.syn_index}")
    
    # Create and run evaluator
    evaluator = SyntheticDataEvaluator(
        config=config,
        syn_index_path=args.syn_index,
        n_per_class=args.n_per_class,
        syn_samples=args.syn_samples,
        batch_size=args.batch_size,
        results_dir=args.results_dir,
        features_dir=args.features_dir,
        seed=args.seed,
        detailed_results=args.detailed_results
    )
    
    evaluator.run(skip_zero_shot=args.no_zero_shot)


if __name__ == "__main__":
    main()

