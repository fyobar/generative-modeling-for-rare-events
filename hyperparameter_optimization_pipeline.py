"""
MC-TimeGAN Hyperparameter Optimization Pipeline

This module provides a comprehensive experimental framework for optimizing
MC-TimeGAN architecture and training parameters to maximize synthetic data quality.

Quality Metrics:
    - PCA Variance Coverage: How well synthetic data spans the real data space
    - Diversity Score: Statistical diversity within synthetic samples
    - Fidelity Score: Similarity to real data distribution
    - Temporal Coherence: Autocorrelation preservation
    - Discriminative Score: Classification performance after augmentation

Optimization Strategy:
    - Grid Search: Exhaustive search over discrete parameter space
    - Random Search: Efficient sampling of continuous parameter space
    - Bayesian Optimization: Smart sequential parameter selection
"""

import numpy as np
import pandas as pd
import torch
import time
from typing import Dict, List, Tuple, Optional, Any
from itertools import product
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import pairwise_distances
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance, ks_2samp
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass, asdict
import json
import pickle
from pathlib import Path

# Local imports
from conditional_timegan_model import MCTimeGAN
from synthetic_data_evaluation import Evaluation


# ==============================================================================
# Data Classes for Configuration
# ==============================================================================

@dataclass
class ArchitectureConfig:
    """MC-TimeGAN architecture configuration."""
    hidden_dim: int = 64
    num_layers: int = 3
    module_name: str = "gru"  # or "lstm"

    def to_dict(self):
        return asdict(self)


@dataclass
class TrainingConfig:
    """Training hyperparameters configuration."""
    epochs: int = 600
    batch_size: int = 512
    learning_rate_g: float = 5e-4
    learning_rate_d: float = 2e-4
    gradient_clip: float = 5.0
    diversity_loss_weight: int = 100

    def to_dict(self):
        return asdict(self)


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""
    architecture: ArchitectureConfig
    training: TrainingConfig
    experiment_id: str
    seed: int = 42

    def to_dict(self):
        return {
            'architecture': self.architecture.to_dict(),
            'training': self.training.to_dict(),
            'experiment_id': self.experiment_id,
            'seed': self.seed
        }


# ==============================================================================
# Quality Metrics
# ==============================================================================

class SyntheticDataQualityMetrics:
    """
    Comprehensive quality assessment for synthetic time series data.

    Focuses on measuring diversity and fidelity of generated samples
    relative to real minority class (y=1) samples.
    """

    def __init__(self):
        """Initialize quality metrics evaluator."""
        self.evaluator = Evaluation()

    def compute_pca_variance_coverage(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray,
        n_components: int = 10
    ) -> Dict[str, float]:
        """
        Compute PCA variance coverage metrics.

        Measures how well synthetic data covers the variance space of real data.
        Higher coverage indicates more diverse synthetic samples.

        Args:
            real_data: Real samples (n_real, seq_len, n_features)
            synthetic_data: Synthetic samples (n_synth, seq_len, n_features)
            n_components: Number of principal components to analyze

        Returns:
            dict: PCA metrics including coverage ratio and overlap score
        """
        try:
            # Flatten sequences: (n_samples, seq_len * n_features)
            real_flat = real_data.reshape(real_data.shape[0], -1)
            synth_flat = synthetic_data.reshape(synthetic_data.shape[0], -1)

            # Adjust n_components to be valid
            max_components = min(real_flat.shape[0], real_flat.shape[1]) - 1
            n_components = min(n_components, max_components)

            if n_components < 1:
                n_components = 1

            # Fit PCA on real data
            pca = PCA(n_components=n_components)
            pca.fit(real_flat)
        except Exception as e:
            print(f"⚠️  PCA computation failed: {e}")
            # Return default metrics
            return {
                'pca_mean_coverage': 0.0,
                'pca_quality_normalized': 0.0,
                'pca_coverage_std': 0.0,
                'pca_min_coverage': 0.0,
                'pca_max_coverage': 0.0,
                'pca_area_ratio': 0.0,
                'pca_explained_variance': 0.0,
                'pca_coverage_per_component': []
            }

        # Transform both datasets
        real_pca = pca.transform(real_flat)
        synth_pca = pca.transform(synth_flat)

        # Compute variance in each principal component
        real_var = np.var(real_pca, axis=0)
        synth_var = np.var(synth_pca, axis=0)

        # Variance coverage ratio (should be close to 1.0 for good quality)
        # Values > 1.0 = over-generation, < 1.0 = under-coverage
        coverage_ratio = synth_var / (real_var + 1e-8)

        # Handle NaN values that may arise from numerical issues
        coverage_ratio = np.nan_to_num(coverage_ratio, nan=0.0, posinf=0.0, neginf=0.0)

        mean_coverage = np.mean(coverage_ratio)

        # Quality metric that penalizes deviation from 1.0
        pca_quality = 1.0 - np.mean(np.abs(coverage_ratio - 1.0))
        pca_quality = max(0.0, min(1.0, pca_quality))  # Ensure in [0, 1]

        # Compute overlap in PCA space (using first 2 PCs)
        # Higher overlap = better fidelity, but we want some expansion for diversity
        from scipy.spatial import ConvexHull

        try:
            # Compute convex hulls in 2D PCA space
            real_hull = ConvexHull(real_pca[:, :2])
            synth_hull = ConvexHull(synth_pca[:, :2])

            # Area ratio (synthetic should be >= real for good diversity)
            area_ratio = synth_hull.volume / real_hull.volume
        except:
            area_ratio = 0.0  # Failed to compute hull (too few points or degenerate)

        # Compute explained variance preservation
        explained_var_real = np.sum(pca.explained_variance_ratio_)

        return {
            'pca_mean_coverage': float(mean_coverage),
            'pca_quality_normalized': float(pca_quality),  # NEW: Normalized quality [0, 1]
            'pca_coverage_std': float(np.std(coverage_ratio)),
            'pca_min_coverage': float(np.min(coverage_ratio)),
            'pca_max_coverage': float(np.max(coverage_ratio)),
            'pca_area_ratio': float(area_ratio),
            'pca_explained_variance': float(explained_var_real),
            'pca_coverage_per_component': coverage_ratio.tolist()
        }

    def compute_diversity_score(
        self,
        synthetic_data: np.ndarray,
        metric: str = 'euclidean'
    ) -> Dict[str, float]:
        """
        Compute diversity metrics within synthetic samples.

        Higher diversity indicates more varied synthetic samples,
        which is crucial for effective data augmentation.

        Args:
            synthetic_data: Synthetic samples (n_samples, seq_len, n_features)
            metric: Distance metric ('euclidean', 'cosine', 'manhattan')

        Returns:
            dict: Diversity metrics including mean distance and entropy
        """
        # Flatten sequences
        synth_flat = synthetic_data.reshape(synthetic_data.shape[0], -1)

        # Compute pairwise distances
        distances = pairwise_distances(synth_flat, metric=metric)

        # Extract upper triangle (excluding diagonal)
        upper_tri = distances[np.triu_indices_from(distances, k=1)]

        # Diversity metrics
        mean_distance = np.mean(upper_tri)
        std_distance = np.std(upper_tri)
        min_distance = np.min(upper_tri)

        # Normalized diversity score (0-1, higher = more diverse)
        # Based on ratio of actual diversity to maximum possible diversity
        max_possible_distance = np.max(pairwise_distances(synth_flat, metric=metric))
        normalized_diversity = mean_distance / (max_possible_distance + 1e-8)

        # Entropy-based diversity (using distance histogram)
        hist, _ = np.histogram(upper_tri, bins=50, density=True)
        hist = hist + 1e-10  # Avoid log(0)
        entropy = -np.sum(hist * np.log(hist))

        return {
            'diversity_mean_distance': float(mean_distance),
            'diversity_std_distance': float(std_distance),
            'diversity_min_distance': float(min_distance),
            'diversity_normalized': float(normalized_diversity),
            'diversity_entropy': float(entropy)
        }

    def compute_fidelity_score(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute fidelity metrics (similarity to real data).

        Measures how realistic synthetic data is compared to real data.
        Balance is key: high fidelity but also high diversity.

        Args:
            real_data: Real samples (n_real, seq_len, n_features)
            synthetic_data: Synthetic samples (n_synth, seq_len, n_features)

        Returns:
            dict: Fidelity metrics including distributional distances
        """
        # Flatten sequences
        real_flat = real_data.reshape(real_data.shape[0], -1)
        synth_flat = synthetic_data.reshape(synthetic_data.shape[0], -1)

        # Feature-wise statistics
        real_mean = np.mean(real_flat, axis=0)
        synth_mean = np.mean(synth_flat, axis=0)
        real_std = np.std(real_flat, axis=0)
        synth_std = np.std(synth_flat, axis=0)

        # Mean Absolute Error in statistics
        mae_mean = np.mean(np.abs(real_mean - synth_mean))
        mae_std = np.mean(np.abs(real_std - synth_std))

        # Normalize MAE by data range
        data_range = np.ptp(real_flat)  # Peak-to-peak (max - min)
        mae_mean_normalized = mae_mean / (data_range + 1e-8)
        mae_std_normalized = mae_std / (data_range + 1e-8)

        # Wasserstein distance (per feature, then averaged)
        wasserstein_dists = []
        for i in range(min(100, real_flat.shape[1])):  # Sample 100 features to save time
            wd = wasserstein_distance(real_flat[:, i], synth_flat[:, i])
            wasserstein_dists.append(wd)
        mean_wasserstein = np.mean(wasserstein_dists)

        # Kolmogorov-Smirnov test (per feature)
        ks_statistics = []
        for i in range(min(100, real_flat.shape[1])):
            ks_stat, _ = ks_2samp(real_flat[:, i], synth_flat[:, i])
            ks_statistics.append(ks_stat)
        mean_ks_statistic = np.mean(ks_statistics)

        # Overall fidelity score (0-1, higher = better fidelity)
        # Use normalized MAE
        fidelity_score = 1.0 / (1.0 + mae_mean_normalized + mae_std_normalized)

        return {
            'fidelity_mae_mean': float(mae_mean),
            'fidelity_mae_std': float(mae_std),
            'fidelity_mae_mean_normalized': float(mae_mean_normalized),  # NEW
            'fidelity_mae_std_normalized': float(mae_std_normalized),    # NEW
            'fidelity_wasserstein': float(mean_wasserstein),
            'fidelity_ks_statistic': float(mean_ks_statistic),
            'fidelity_score': float(fidelity_score)
        }

    def compute_temporal_coherence(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray,
        max_lag: int = 5
    ) -> Dict[str, float]:
        """
        Compute temporal coherence metrics (autocorrelation preservation).

        Measures how well synthetic data preserves temporal patterns.

        Args:
            real_data: Real samples (n_real, seq_len, n_features)
            synthetic_data: Synthetic samples (n_synth, seq_len, n_features)
            max_lag: Maximum lag for autocorrelation

        Returns:
            dict: Temporal coherence metrics
        """
        def compute_autocorr(data, lag):
            """Compute autocorrelation at given lag."""
            n_samples, seq_len, n_features = data.shape
            correlations = []

            for i in range(n_samples):
                for j in range(n_features):
                    series = data[i, :, j]
                    if seq_len > lag:
                        corr = np.corrcoef(series[:-lag], series[lag:])[0, 1]
                        if not np.isnan(corr):
                            correlations.append(corr)

            return np.mean(correlations) if correlations else 0.0

        # Compute autocorrelations for different lags
        real_autocorrs = []
        synth_autocorrs = []

        for lag in range(1, max_lag + 1):
            real_autocorrs.append(compute_autocorr(real_data, lag))
            synth_autocorrs.append(compute_autocorr(synthetic_data, lag))

        # Mean Absolute Error in autocorrelations
        mae_autocorr = np.mean(np.abs(np.array(real_autocorrs) - np.array(synth_autocorrs)))

        # Temporal coherence score (0-1, higher = better)
        coherence_score = 1.0 / (1.0 + mae_autocorr)

        return {
            'temporal_mae_autocorr': float(mae_autocorr),
            'temporal_coherence_score': float(coherence_score),
            'temporal_real_autocorr_mean': float(np.mean(real_autocorrs)),
            'temporal_synth_autocorr_mean': float(np.mean(synth_autocorrs))
        }

    def compute_all_metrics(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray,
        n_pca_components: int = 10
    ) -> Dict[str, float]:
        """
        Compute all quality metrics for comprehensive evaluation.

        Args:
            real_data: Real minority class samples (n_real, seq_len, n_features)
            synthetic_data: Generated synthetic samples (n_synth, seq_len, n_features)
            n_pca_components: Number of PCA components to analyze

        Returns:
            dict: All quality metrics combined
        """
        metrics = {}

        print("Computing PCA variance coverage...")
        pca_metrics = self.compute_pca_variance_coverage(
            real_data, synthetic_data, n_pca_components
        )
        if pca_metrics is None:
            print("⚠️  PCA metrics returned None, using defaults")
            pca_metrics = {
                'pca_mean_coverage': 0.0,
                'pca_quality_normalized': 0.0,
                'pca_coverage_std': 0.0,
                'pca_min_coverage': 0.0,
                'pca_max_coverage': 0.0,
                'pca_area_ratio': 0.0,
                'pca_explained_variance': 0.0,
                'pca_coverage_per_component': []
            }
        metrics.update(pca_metrics)

        print("Computing diversity score...")
        metrics.update(self.compute_diversity_score(synthetic_data))

        print("Computing fidelity score...")
        metrics.update(self.compute_fidelity_score(real_data, synthetic_data))

        print("Computing temporal coherence...")
        metrics.update(self.compute_temporal_coherence(real_data, synthetic_data))

        # Compute composite quality score
        # Balanced weights across all quality dimensions
        # Use normalized PCA quality (penalizes deviation from 1.0)
        composite_score = (
            0.25 * metrics.get('pca_quality_normalized', 0.0) +       # PCA balance (target = 1.0)
            0.25 * metrics.get('diversity_normalized', 0.0) +         # Internal diversity
            0.25 * metrics.get('fidelity_score', 0.0) +               # Realism (now normalized)
            0.25 * metrics.get('temporal_coherence_score', 0.0)       # Temporal patterns
        )

        metrics['composite_quality_score'] = float(composite_score)

        # Add diagnostic warnings
        warnings = []
        if metrics['pca_max_coverage'] > 2.0:
            warnings.append(f"⚠️  PCA over-generation detected (max coverage: {metrics['pca_max_coverage']:.2f})")
        if metrics['temporal_synth_autocorr_mean'] < 0.5 * metrics['temporal_real_autocorr_mean']:
            warnings.append(f"⚠️  Weak temporal patterns (synth: {metrics['temporal_synth_autocorr_mean']:.3f} vs real: {metrics['temporal_real_autocorr_mean']:.3f})")
        if metrics['fidelity_ks_statistic'] > 0.3:
            warnings.append(f"⚠️  High KS statistic ({metrics['fidelity_ks_statistic']:.3f}) indicates distribution mismatch")

        metrics['quality_warnings'] = warnings

        return metrics


# ==============================================================================
# Experiment Runner
# ==============================================================================

class MCTimeGANExperimentRunner:
    """
    Comprehensive experimental framework for MC-TimeGAN optimization.

    Supports multiple search strategies and automatic result tracking.
    """

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        output_dir: str = "timegan_experiments",
        device=None
    ):
        """
        Initialize experiment runner.

        Args:
            X_train: Training sequences (n_samples, seq_len, n_features)
            y_train: Training labels (n_samples, seq_len, 1)
            X_val: Validation sequences (optional)
            y_val: Validation labels (optional)
            output_dir: Directory for saving results
            device: torch.device object, or string 'cpu'/'cuda'.
                    Defaults to CUDA if available, CPU otherwise.
        """
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val

        # auto-detects CUDA; accepts both str and torch.device.

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device) if isinstance(device, str) else device


        print(f"MCTimeGANExperimentRunner using device: {self.device}")

        # Extract minority class samples for evaluation
        if len(y_train.shape) == 3:
            # Take last timestep label
            y_flat = y_train[:, -1, 0]
        else:
            y_flat = y_train

        self.X_minority = X_train[y_flat == 1]
        print(f"Minority class samples for evaluation: {len(self.X_minority)}")

        # Create output directory
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

        # Initialize quality metrics
        self.quality_metrics = EnhancedSyntheticDataQualityMetricsNormalized()

        # Results storage
        self.results = []

    def train_and_evaluate(
        self,
        config: ExperimentConfig,
        n_synthetic: int = 200,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Train MC-TimeGAN with given configuration and evaluate quality.

        Args:
            config: Experiment configuration
            n_synthetic: Number of synthetic samples to generate
            verbose: Print progress

        Returns:
            dict: Complete experiment results including metrics and timing
        """
        if verbose:
            print(f"\n{'='*80}")
            print(f"Experiment: {config.experiment_id}")
            print(f"{'='*80}")
            print(f"Architecture: {config.architecture}")
            print(f"Training: {config.training}")

        # Set random seed
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

        # Initialize model
        model = MCTimeGAN(
            module_name=config.architecture.module_name,
            input_features=self.X_train.shape[-1],
            input_conditions=1,
            hidden_dim=config.architecture.hidden_dim,
            num_layers=config.architecture.num_layers,
            epochs=config.training.epochs,
            batch_size=config.training.batch_size,
            learning_rate=config.training.learning_rate_g,
            use_gradient_clipping=config.training.gradient_clip > 0.0,
            gradient_clip_value=config.training.gradient_clip,
            use_diversity_loss=config.training.diversity_loss_weight > 0.0,
            diversity_loss_weight=config.training.diversity_loss_weight
        ).to(self.device)

        # Override discriminator optimizer with separate learning rate
        model.optimizer_d = torch.optim.Adam(
            [
                {'params': model.condnet.parameters()},
                {'params': model.discriminator.parameters()}
            ],
            lr=config.training.learning_rate_d
        )

        # Training with timing
        start_time = time.time()

        try:
            model.fit(self.X_train, cond=self.y_train)
            training_time = time.time() - start_time
            training_success = True
            error_message = None
        except Exception as e:
            training_time = time.time() - start_time
            training_success = False
            error_message = str(e)
            print(f"❌ Training failed: {e}")
            return {
                'config': config.to_dict(),
                'training_success': False,
                'error_message': error_message,
                'training_time': training_time
            }

        # Generate synthetic data
        if verbose:
            print(f"\nGenerating {n_synthetic} synthetic samples...")

        gen_shape = (n_synthetic, self.X_train.shape[1], self.X_train.shape[2])
        y_cond = np.ones((n_synthetic, self.X_train.shape[1], 1), dtype=np.float32)

        try:
            synthetic_data = model.transform(gen_shape, cond=y_cond)
            generation_success = True
        except Exception as e:
            print(f"❌ Generation failed: {e}")
            return {
                'config': config.to_dict(),
                'training_success': True,
                'generation_success': False,
                'error_message': str(e),
                'training_time': training_time
            }

        # Evaluate quality
        if verbose:
            print("\nEvaluating synthetic data quality...")

        quality_metrics = self.quality_metrics.compute_all_metrics(
            self.X_minority,
            synthetic_data,
            n_pca_components=min(10, self.X_minority.shape[0] - 1)
        )

        # Extract final losses
        if hasattr(model, 'losses') and len(model.losses) > 0:
            final_losses = {
                'final_loss_g': float(model.losses[-1][1]),
                'final_loss_e': float(model.losses[-1][2]),
                'final_loss_d': float(model.losses[-1][3]),
                'mean_loss_g_last50': float(np.mean([l[1] for l in model.losses[-50:]])),
                'mean_loss_e_last50': float(np.mean([l[2] for l in model.losses[-50:]])),
                'mean_loss_d_last50': float(np.mean([l[3] for l in model.losses[-50:]]))
            }
        else:
            final_losses = {}

        # Compile results
        results = {
            'config': config.to_dict(),
            'training_success': training_success,
            'generation_success': generation_success,
            'training_time': training_time,
            'quality_metrics': quality_metrics,
            'final_losses': final_losses,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }

        if verbose:
            print(f"\n{'='*80}")
            print("Quality Metrics Summary:")
            print(f"{'='*80}")
            print(f"  Composite Quality Score: {quality_metrics['composite_quality_score']:.4f}")
            print(f"  PCA Coverage:           {quality_metrics['pca_mean_coverage']:.4f}")
            print(f"  Diversity Score:        {quality_metrics['diversity_normalized']:.4f}")
            print(f"  Fidelity Score:         {quality_metrics['fidelity_score']:.4f}")
            print(f"  Temporal Coherence:     {quality_metrics['temporal_coherence_score']:.4f}")
            print(f"  Training Time:          {training_time/60:.1f} minutes")
            print(f"{'='*80}\n")

        return results

    def grid_search(
        self,
        param_grid: Dict[str, List],
        n_synthetic: int = 200,
        save_frequency: int = 1
    ) -> pd.DataFrame:
        """
        Perform grid search over hyperparameter space.

        Args:
            param_grid: Dictionary of parameter lists to search
                Example: {
                    'hidden_dim': [32, 64, 128],
                    'num_layers': [2, 3],
                    'learning_rate_g': [1e-4, 5e-4, 1e-3],
                    'epochs': [300, 600]
                }
            n_synthetic: Number of synthetic samples to generate per experiment
            save_frequency: Save results every N experiments

        Returns:
            DataFrame with all experiment results
        """
        print(f"\n{'='*80}")
        print("GRID SEARCH OPTIMIZATION")
        print(f"{'='*80}")
        print(f"Parameter Grid: {param_grid}")

        # Generate all combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        combinations = list(product(*param_values))

        total_experiments = len(combinations)
        print(f"Total experiments: {total_experiments}")
        print(f"{'='*80}\n")

        for idx, params in enumerate(combinations, 1):
            # Create configuration
            param_dict = dict(zip(param_names, params))

            arch_config = ArchitectureConfig(
                hidden_dim=param_dict.get('hidden_dim', 64),
                num_layers=param_dict.get('num_layers', 3),
                module_name=param_dict.get('module_name', 'gru')
            )

            training_config = TrainingConfig(
                epochs=param_dict.get('epochs', 600),
                batch_size=param_dict.get('batch_size', 64),
                learning_rate_g=param_dict.get('learning_rate_g', 5e-4),
                learning_rate_d=param_dict.get('learning_rate_d', 2e-4),
                gradient_clip=param_dict.get('gradient_clip', 5.0),
                diversity_loss_weight=param_dict.get('diversity_loss_weight', 100)

            )

            exp_config = ExperimentConfig(
                architecture=arch_config,
                training=training_config,
                experiment_id=f"grid_search_{idx:03d}",
                seed=42
            )

            # Run experiment
            print(f"\n[{idx}/{total_experiments}] Running experiment...")
            results = self.train_and_evaluate(exp_config, n_synthetic=n_synthetic)
            self.results.append(results)

            # Save intermediate results
            if idx % save_frequency == 0:
                self.save_results()

        # Final save
        self.save_results()

        return self.get_results_dataframe()

    def random_search(
        self,
        param_distributions: Dict[str, tuple],
        n_iterations: int = 20,
        n_synthetic: int = 200,
        save_frequency: int = 5
    ) -> pd.DataFrame:
        """
        Perform random search over hyperparameter space.

        More efficient than grid search for continuous parameters.

        Args:
            param_distributions: Dictionary of (min, max) tuples or lists
                Example: {
                    'hidden_dim': (32, 128),  # Sample uniformly
                    'learning_rate_g': (1e-5, 1e-3),  # Log-uniform
                    'num_layers': [2, 3, 4]  # Discrete choices
                }
            n_iterations: Number of random configurations to try
            n_synthetic: Number of synthetic samples per experiment
            save_frequency: Save results every N experiments

        Returns:
            DataFrame with all experiment results
        """
        print(f"\n{'='*80}")
        print("RANDOM SEARCH OPTIMIZATION")
        print(f"{'='*80}")
        print(f"Parameter Distributions: {param_distributions}")
        print(f"Total iterations: {n_iterations}")
        print(f"{'='*80}\n")

        for idx in range(1, n_iterations + 1):
            # Sample parameters
            param_dict = {}
            for param_name, distribution in param_distributions.items():
                if isinstance(distribution, (list, tuple)) and len(distribution) == 2 and \
                   not isinstance(distribution, list):
                    # Continuous range (min, max)
                    min_val, max_val = distribution
                    if 'learning_rate' in param_name:
                        # Log-uniform for learning rates
                        param_dict[param_name] = np.exp(np.random.uniform(
                            np.log(min_val), np.log(max_val)
                        ))
                    else:
                        # Uniform sampling
                        if isinstance(min_val, int):
                            param_dict[param_name] = np.random.randint(min_val, max_val + 1)
                        else:
                            param_dict[param_name] = np.random.uniform(min_val, max_val)
                else:
                    # Discrete choices
                    param_dict[param_name] = np.random.choice(distribution)

            # Create configuration
            arch_config = ArchitectureConfig(
                hidden_dim=int(param_dict.get('hidden_dim', 64)),
                num_layers=int(param_dict.get('num_layers', 3)),
                module_name=param_dict.get('module_name', 'gru')
            )

            training_config = TrainingConfig(
                epochs=int(param_dict.get('epochs', 600)),
                batch_size=int(param_dict.get('batch_size', 64)),
                learning_rate_g=float(param_dict.get('learning_rate_g', 5e-4)),
                learning_rate_d=float(param_dict.get('learning_rate_d', 2e-4)),
                gradient_clip=float(param_dict.get('gradient_clip', 5.0)),
                diversity_loss_weight=int(param_dict.get('diversity_loss_weight', 100))

            )

            exp_config = ExperimentConfig(
                architecture=arch_config,
                training=training_config,
                experiment_id=f"random_search_{idx:03d}",
                seed=42 + idx  # Different seed per iteration
            )

            # Run experiment
            print(f"\n[{idx}/{n_iterations}] Running experiment...")
            results = self.train_and_evaluate(exp_config, n_synthetic=n_synthetic)
            self.results.append(results)

            # Save intermediate results
            if idx % save_frequency == 0:
                self.save_results()

        # Final save
        self.save_results()

        return self.get_results_dataframe()

    def get_results_dataframe(self) -> pd.DataFrame:
        """
        Convert results to pandas DataFrame for analysis.

        Returns:
            DataFrame with flattened experiment results
        """
        if not self.results:
            return pd.DataFrame()

        rows = []
        for result in self.results:
            row = {
                'experiment_id': result['config']['experiment_id'],
                'training_success': result['training_success'],
                'training_time': result.get('training_time', 0)
            }

            # Add architecture parameters
            if 'architecture' in result['config']:
                for key, val in result['config']['architecture'].items():
                    row[f'arch_{key}'] = val

            # Add training parameters
            if 'training' in result['config']:
                for key, val in result['config']['training'].items():
                    row[f'train_{key}'] = val

            # Add quality metrics
            if 'quality_metrics' in result:
                for key, val in result['quality_metrics'].items():
                    if not isinstance(val, list):  # Skip list metrics for DataFrame
                        row[f'metric_{key}'] = val

            # Add final losses
            if 'final_losses' in result:
                row.update(result['final_losses'])

            rows.append(row)

        return pd.DataFrame(rows)

    def save_results(self, filename: str = "experiment_results.json"):
        """Save all results to JSON file."""
        filepath = self.output_dir / filename
        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"✅ Results saved to {filepath}")

    def load_results(self, filename: str = "experiment_results.json"):
        """Load results from JSON file."""
        filepath = self.output_dir / filename
        with open(filepath, 'r') as f:
            self.results = json.load(f)
        print(f"✅ Results loaded from {filepath}")

    def get_best_configuration(
        self,
        metric: str = 'composite_quality_score',
        top_n: int = 5
    ) -> pd.DataFrame:
        """
        Get top N configurations by specified metric.

        Args:
            metric: Metric to optimize ('composite_quality_score', 'pca_mean_coverage', etc.)
            top_n: Number of top configurations to return

        Returns:
            DataFrame with top N configurations
        """
        df = self.get_results_dataframe()

        if df.empty:
            print("No results available")
            return df

        metric_col = f'metric_{metric}'
        if metric_col not in df.columns:
            print(f"Metric '{metric}' not found. Available metrics:")
            print([col.replace('metric_', '') for col in df.columns if col.startswith('metric_')])
            return df.head(0)

        # Sort by metric (descending) and return top N
        top_configs = df.nlargest(top_n, metric_col)

        print(f"\n{'='*80}")
        print(f"TOP {top_n} CONFIGURATIONS BY {metric}")
        print(f"{'='*80}\n")
        print(top_configs[['experiment_id', metric_col, 'arch_hidden_dim',
                           'arch_num_layers', 'train_learning_rate_g',
                           'training_time']].to_string(index=False))
        print(f"\n{'='*80}")

        return top_configs


# ==============================================================================
# Visualization and Reporting
# ==============================================================================

class ExperimentVisualizer:
    """Visualization tools for experiment results."""

    @staticmethod
    def plot_parameter_importance(
        df: pd.DataFrame,
        target_metric: str = 'metric_composite_quality_score',
        figsize: Tuple[int, int] = (16, 10)
    ):
        """
        Plot how each parameter affects the target metric.

        Args:
            df: Results DataFrame
            target_metric: Metric to analyze
            figsize: Figure size
        """
        # Filter parameter columns
        arch_cols = [col for col in df.columns if col.startswith('arch_')]
        train_cols = [col for col in df.columns if col.startswith('train_')]
        param_cols = arch_cols + train_cols

        n_params = len(param_cols)
        n_cols = 3
        n_rows = (n_params + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten()

        for idx, param in enumerate(param_cols):
            ax = axes[idx]

            # Group by parameter and compute mean metric
            grouped = df.groupby(param)[target_metric].agg(['mean', 'std', 'count'])

            if len(grouped) > 1:
                grouped['mean'].plot(kind='bar', ax=ax, yerr=grouped['std'],
                                    capsize=4, alpha=0.7, color='steelblue')
                ax.set_title(f'{param} vs {target_metric.replace("metric_", "")}',
                           fontweight='bold', fontsize=10)
                ax.set_xlabel(param.replace('arch_', '').replace('train_', ''),
                            fontweight='bold')
                ax.set_ylabel('Mean Quality Score', fontweight='bold')
                ax.grid(alpha=0.3, linestyle='--')
                ax.tick_params(axis='x', rotation=45)
            else:
                ax.text(0.5, 0.5, f'{param}\n(Single value)',
                       ha='center', va='center', transform=ax.transAxes)
                ax.axis('off')

        # Remove extra subplots
        for idx in range(n_params, len(axes)):
            axes[idx].axis('off')

        plt.tight_layout()
        plt.savefig('parameter_importance.png', dpi=300, bbox_inches='tight')
        plt.show()

    @staticmethod
    def plot_metrics_correlation(
        df: pd.DataFrame,
        figsize: Tuple[int, int] = (12, 10)
    ):
        """
        Plot correlation heatmap of quality metrics.

        Args:
            df: Results DataFrame
            figsize: Figure size
        """
        # Extract metric columns
        metric_cols = [col for col in df.columns if col.startswith('metric_')]

        if len(metric_cols) < 2:
            print("Not enough metrics for correlation analysis")
            return

        # Compute correlation
        corr = df[metric_cols].corr()

        # Rename columns for better readability
        corr.columns = [col.replace('metric_', '') for col in corr.columns]
        corr.index = [idx.replace('metric_', '') for idx in corr.index]

        # Plot
        plt.figure(figsize=figsize)
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=1,
                   cbar_kws={'label': 'Correlation'})
        plt.title('Quality Metrics Correlation Matrix',
                 fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('metrics_correlation.png', dpi=300, bbox_inches='tight')
        plt.show()

    @staticmethod
    def plot_experiment_summary(
        df: pd.DataFrame,
        figsize: Tuple[int, int] = (18, 12)
    ):
        """
        Create comprehensive summary visualization.

        Args:
            df: Results DataFrame
            figsize: Figure size
        """
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # Plot 1: Composite Score Distribution
        ax1 = fig.add_subplot(gs[0, :])
        df['metric_composite_quality_score'].plot(kind='bar', ax=ax1,
                                                   color='steelblue', alpha=0.7)
        ax1.axhline(df['metric_composite_quality_score'].mean(),
                   color='red', linestyle='--', label='Mean', linewidth=2)
        ax1.set_title('Composite Quality Score by Experiment',
                     fontsize=13, fontweight='bold')
        ax1.set_xlabel('Experiment', fontweight='bold')
        ax1.set_ylabel('Quality Score', fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3, axis='y')

        # Plot 2: PCA Coverage vs Diversity
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.scatter(df['metric_pca_mean_coverage'],
                   df['metric_diversity_normalized'],
                   c=df['metric_composite_quality_score'],
                   cmap='viridis', s=100, alpha=0.7, edgecolors='black')
        ax2.set_xlabel('PCA Coverage', fontweight='bold')
        ax2.set_ylabel('Diversity', fontweight='bold')
        ax2.set_title('Coverage vs Diversity', fontweight='bold')
        ax2.grid(alpha=0.3)

        # Plot 3: Fidelity vs Temporal Coherence
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.scatter(df['metric_fidelity_score'],
                   df['metric_temporal_coherence_score'],
                   c=df['metric_composite_quality_score'],
                   cmap='viridis', s=100, alpha=0.7, edgecolors='black')
        ax3.set_xlabel('Fidelity Score', fontweight='bold')
        ax3.set_ylabel('Temporal Coherence', fontweight='bold')
        ax3.set_title('Fidelity vs Coherence', fontweight='bold')
        ax3.grid(alpha=0.3)

        # Plot 4: Training Time Distribution
        ax4 = fig.add_subplot(gs[1, 2])
        df['training_time'].plot(kind='hist', bins=20, ax=ax4,
                                color='coral', alpha=0.7, edgecolor='black')
        ax4.set_xlabel('Training Time (seconds)', fontweight='bold')
        ax4.set_ylabel('Frequency', fontweight='bold')
        ax4.set_title('Training Time Distribution', fontweight='bold')
        ax4.grid(alpha=0.3, axis='y')

        # Plot 5-7: Loss distributions
        if 'mean_loss_g_last50' in df.columns:
            ax5 = fig.add_subplot(gs[2, 0])
            df['mean_loss_g_last50'].plot(kind='box', ax=ax5, vert=True)
            ax5.set_title('Generator Loss', fontweight='bold')
            ax5.set_ylabel('Loss', fontweight='bold')
            ax5.grid(alpha=0.3, axis='y')

            ax6 = fig.add_subplot(gs[2, 1])
            df['mean_loss_e_last50'].plot(kind='box', ax=ax6, vert=True)
            ax6.set_title('Embedder Loss', fontweight='bold')
            ax6.set_ylabel('Loss', fontweight='bold')
            ax6.grid(alpha=0.3, axis='y')

            ax7 = fig.add_subplot(gs[2, 2])
            df['mean_loss_d_last50'].plot(kind='box', ax=ax7, vert=True)
            ax7.set_title('Discriminator Loss', fontweight='bold')
            ax7.set_ylabel('Loss', fontweight='bold')
            ax7.grid(alpha=0.3, axis='y')

        plt.suptitle('MC-TimeGAN Hyperparameter Optimization Summary',
                    fontsize=16, fontweight='bold', y=0.995)
        plt.savefig('experiment_summary.png', dpi=300, bbox_inches='tight')
        plt.show()


# ==============================================================================
# Example Usage
# ==============================================================================

if __name__ == "__main__":
    print("MC-TimeGAN Hyperparameter Optimization Pipeline")
    print("=" * 80)
    print("\nThis module provides comprehensive tools for optimizing MC-TimeGAN")
    print("architecture and training parameters to maximize synthetic data quality.")
    print("\nExample usage:")
    print("""
    # Initialize runner
    runner = MCTimeGANExperimentRunner(
        X_train=X_tr,
        y_train=y_tr,
        output_dir="experiments"
    )

    # Grid search
    param_grid = {
        'hidden_dim': [32, 64, 96],
        'num_layers': [2, 3],
        'learning_rate_g': [1e-4, 5e-4],
        'epochs': [300, 600]
    }
    results_df = runner.grid_search(param_grid)

    # Get best configuration
    best = runner.get_best_configuration(metric='composite_quality_score', top_n=3)

    # Visualize
    visualizer = ExperimentVisualizer()
    visualizer.plot_experiment_summary(results_df)
    """)


class EnhancedSyntheticDataQualityMetrics(SyntheticDataQualityMetrics):
    """
    Enhanced quality assessment for synthetic multivariate time series.

    Adds:
    - Multivariate temporal fidelity using DTW
    - Spectral coherence metrics
    - Cross-feature autocorrelation
    - Optional higher-dimensional PCA coverage
    """

    def compute_dtw_diversity(
        self,
        synthetic_data: np.ndarray,
        max_samples: int = 100
    ) -> Dict[str, float]:
        """
        Compute diversity using Dynamic Time Warping (DTW) distances
        between sequences to account for temporal patterns.

        Args:
            synthetic_data: Synthetic samples (n_samples, seq_len, n_features)
            max_samples: Max samples to compute pairwise DTW (computationally expensive)

        Returns:
            dict: DTW-based diversity metrics
        """
        from fastdtw import fastdtw
        import random

        n_samples = synthetic_data.shape[0]
        indices = list(range(n_samples))
        if n_samples > max_samples:
            indices = random.sample(indices, max_samples)

        dtw_distances = []
        for i, j in itertools.combinations(indices, 2):
            series_i = synthetic_data[i].reshape(synthetic_data.shape[1], -1)
            series_j = synthetic_data[j].reshape(synthetic_data.shape[1], -1)
            dist, _ = fastdtw(series_i, series_j)
            dtw_distances.append(dist)

        dtw_distances = np.array(dtw_distances)
        return {
            'dtw_diversity_mean': float(np.mean(dtw_distances)),
            'dtw_diversity_std': float(np.std(dtw_distances)),
            'dtw_diversity_min': float(np.min(dtw_distances)),
            'dtw_diversity_max': float(np.max(dtw_distances))
        }

    def compute_spectral_coherence(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute spectral similarity between real and synthetic sequences.

        Uses Fourier Transform to compare power spectra per feature.

        Returns:
            dict: Mean spectral correlation across features
        """
        from scipy.signal import periodogram

        n_features = real_data.shape[2]
        correlations = []

        for f in range(n_features):
            real_ps = np.mean([periodogram(r[:, f])[1] for r in real_data], axis=0)
            synth_ps = np.mean([periodogram(s[:, f])[1] for s in synthetic_data], axis=0)
            corr = np.corrcoef(real_ps, synth_ps)[0, 1]
            if not np.isnan(corr):
                correlations.append(corr)

        return {
            'spectral_mean_corr': float(np.mean(correlations)),
            'spectral_std_corr': float(np.std(correlations))
        }

    def compute_cross_feature_autocorr(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray,
        max_lag: int = 5
    ) -> Dict[str, float]:
        """
        Compute autocorrelation between features (cross-feature correlations)
        to better capture multivariate temporal dependencies.
        """
        def cross_autocorr(series1, series2, lag):
            if len(series1) > lag:
                return np.corrcoef(series1[:-lag], series2[lag:])[0, 1]
            return 0.0

        n_samples, seq_len, n_features = real_data.shape
        real_corrs, synth_corrs = [], []

        for lag in range(1, max_lag + 1):
            for i, j in itertools.combinations(range(n_features), 2):
                # Take mean over samples
                real_vals = np.mean([cross_autocorr(real_data[s, :, i], real_data[s, :, j], lag) for s in range(n_samples)])
                synth_vals = np.mean([cross_autocorr(synthetic_data[s, :, i], synthetic_data[s, :, j], lag) for s in range(n_samples)])
                if not np.isnan(real_vals):
                    real_corrs.append(real_vals)
                if not np.isnan(synth_vals):
                    synth_corrs.append(synth_vals)

        mae_cross_autocorr = np.mean(np.abs(np.array(real_corrs) - np.array(synth_corrs)))
        coherence_score = 1.0 / (1.0 + mae_cross_autocorr)

        return {
            'cross_autocorr_mae': float(mae_cross_autocorr),
            'cross_autocorr_score': float(coherence_score)
        }

    def compute_all_enhanced_metrics(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray,
        n_pca_components: int = 10
    ) -> Dict[str, float]:
        """
        Compute all enhanced quality metrics and composite score.
        """
        metrics = super().compute_all_metrics(real_data, synthetic_data, n_pca_components)

        print("Computing DTW-based diversity...")
        metrics.update(self.compute_dtw_diversity(synthetic_data))

        print("Computing spectral coherence...")
        metrics.update(self.compute_spectral_coherence(real_data, synthetic_data))

        print("Computing cross-feature autocorrelation...")
        metrics.update(self.compute_cross_feature_autocorr(real_data, synthetic_data))

        # Enhanced composite score: adds DTW, spectral, cross-feature coherence
        composite_score = (
            0.25 * metrics['pca_mean_coverage'] +
            0.15 * metrics['diversity_normalized'] +
            0.15 * metrics['fidelity_score'] +
            0.15 * metrics['temporal_coherence_score'] +
            0.10 * metrics.get('dtw_diversity_mean', 0) +
            0.10 * metrics.get('spectral_mean_corr', 0) +
            0.10 * metrics.get('cross_autocorr_score', 0)
        )
        metrics['enhanced_composite_score'] = float(composite_score)

        return metrics





class EnhancedSyntheticDataQualityMetricsNormalized(EnhancedSyntheticDataQualityMetrics):
    """
    Enhanced synthetic time series quality metrics with normalized PCA coverage.
    Ensures fair weighting in composite score alongside diversity, fidelity, and temporal metrics.
    """

    def compute_pca_variance_coverage(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray,
        n_components: int = 10,
        max_expected_ratio: float = 2.0  # normalization upper bound
    ) -> Dict[str, float]:
        """
        Compute PCA variance coverage metrics and normalize to [0,1].
        """
        # Flatten sequences
        real_flat = real_data.reshape(real_data.shape[0], -1)
        synth_flat = synthetic_data.reshape(synthetic_data.shape[0], -1)

        # Fit PCA on real data
        pca = PCA(n_components=n_components)
        pca.fit(real_flat)

        # Transform both datasets
        real_pca = pca.transform(real_flat)
        synth_pca = pca.transform(synth_flat)

        # Compute variance in each principal component
        real_var = np.var(real_pca, axis=0)
        synth_var = np.var(synth_pca, axis=0)

        # Variance coverage ratio
        coverage_ratio = synth_var / (real_var + 1e-8)
        mean_coverage = np.mean(coverage_ratio)

        # Normalize mean coverage to [0,1]
        normalized_mean_coverage = np.clip(mean_coverage / max_expected_ratio, 0, 1)

        # Convex hull area ratio (optional)
        from scipy.spatial import ConvexHull
        try:
            real_hull = ConvexHull(real_pca[:, :2])
            synth_hull = ConvexHull(synth_pca[:, :2])
            area_ratio = synth_hull.volume / real_hull.volume
        except:
            area_ratio = 0.0

        explained_var_real = np.sum(pca.explained_variance_ratio_)

        return {
            'pca_mean_coverage': float(normalized_mean_coverage),  # normalized
            'pca_coverage_std': float(np.std(coverage_ratio)),
            'pca_min_coverage': float(np.min(coverage_ratio)),
            'pca_max_coverage': float(np.max(coverage_ratio)),
            'pca_area_ratio': float(area_ratio),
            'pca_explained_variance': float(explained_var_real),
            'pca_coverage_per_component': coverage_ratio.tolist()
        }

    def compute_all_enhanced_metrics(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray,
        n_pca_components: int = 10
    ) -> Dict[str, float]:
        """
        Compute all enhanced metrics with normalized PCA coverage.
        """
        metrics = super().compute_all_enhanced_metrics(real_data, synthetic_data, n_pca_components)

        # Ensure PCA mean coverage is normalized
        metrics['pca_mean_coverage'] = np.clip(metrics['pca_mean_coverage'], 0, 1)

        # Recompute enhanced composite score with normalized PCA coverage
        composite_score = (
            0.25 * metrics['pca_mean_coverage'] +
            0.15 * metrics['diversity_normalized'] +
            0.15 * metrics['fidelity_score'] +
            0.15 * metrics['temporal_coherence_score'] +
            0.10 * metrics.get('dtw_diversity_mean', 0) +
            0.10 * metrics.get('spectral_mean_corr', 0) +
            0.10 * metrics.get('cross_autocorr_score', 0)
        )
        metrics['enhanced_composite_score'] = float(composite_score)

        return metrics