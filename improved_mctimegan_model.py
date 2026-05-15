"""
Conditional TimeGAN Model

Modified version of MC-TimeGAN from:
https://github.com/KIT-IAI/MC-TimeGAN/blob/main/helper/mctimegan.py

This implementation extends the original MC-TimeGAN architecture
"""

import time
from itertools import chain, cycle
from typing import Optional, Dict, Any, Tuple

import numpy as np
import torch
from torch import nn


# ============================================================================
# Utility Functions
# ============================================================================

def seed_worker() -> None:
    """
    Initialize random seed for DataLoader workers to ensure reproducibility.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)


# Global random number generator for reproducibility
g = torch.Generator()
g.manual_seed(0)


# ============================================================================
# Neural Network Components
# ============================================================================

class ConditioningNetwork(nn.Module):
    """
    Processes auxiliary conditioning variables into a latent representation.

    Maps input conditions to a fixed-size embedding that can be concatenated
    with the main data features throughout the network.
    """

    def __init__(self, input_size: int, condition_size: int):
        """
        Args:
            input_size: Dimensionality of input conditioning variables
            condition_size: Dimensionality of output conditioning embedding
        """
        super().__init__()
        self.condition = nn.Sequential(
            nn.Linear(input_size, 8),
            nn.Tanh(),
            nn.Linear(8, condition_size)
        )

    def forward(self, conds: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """
        Process conditioning variables.

        Args:
            conds: Input conditions [batch, condition_features] or None

        Returns:
            Processed conditions [batch, condition_size] or None
        """
        return self.condition(conds) if conds is not None else None


class Embedder(nn.Module):
    """
    Encodes input sequences into a latent representation.

    Compresses real time series data into a lower-dimensional latent space
    using an RNN followed by a non-linear transformation. The Sigmoid activation
    bounds the latent space to [0, 1].
    """

    def __init__(self, module_name: str, input_features: int, hidden_dim: int, num_layers: int):
        """
        Args:
            module_name: RNN type ('gru' or 'lstm')
            input_features: Dimensionality of input features (including conditioning)
            hidden_dim: Hidden state dimensionality
            num_layers: Number of RNN layers
        """
        super().__init__()
        assert module_name in ["gru", "lstm"], f"module_name must be 'gru' or 'lstm', got {module_name}"

        rnn_class = nn.GRU if module_name == "gru" else nn.LSTM
        self.rnn = rnn_class(
            input_size=input_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        # Post-processing: bounds latent space to [0, 1] for stability
        self.model = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor, c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Encode input sequence to latent representation.

        Args:
            x: Input sequences [batch, seq_len, features]
            c: Conditioning embedding [batch, seq_len, cond_size] or None

        Returns:
            Latent representation [batch, seq_len, hidden_dim]
        """
        if c is not None:
            x = torch.cat([x, c], dim=-1)

        seq, _ = self.rnn(x)
        return self.model(seq)


class Recovery(nn.Module):
    """
    Decodes latent representations back to the original data space.

    Reconstructs time series data from latent representations using an RNN
    followed by a linear transformation. The Sigmoid activation ensures
    reconstructed values are bounded to [0, 1].
    """

    def __init__(self, module_name: str, input_features: int, hidden_dim: int, num_layers: int):
        """
        Args:
            module_name: RNN type ('gru' or 'lstm')
            input_features: Dimensionality of output features
            hidden_dim: Hidden state dimensionality (including conditioning)
            num_layers: Number of RNN layers
        """
        super().__init__()
        assert module_name in ["gru", "lstm"], f"module_name must be 'gru' or 'lstm', got {module_name}"

        rnn_class = nn.GRU if module_name == "gru" else nn.LSTM
        self.rnn = rnn_class(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        # Output transformation: maps to original feature space
        self.model = nn.Sequential(
            nn.Linear(hidden_dim, input_features),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor, c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Decode latent representation to original space.

        Args:
            x: Latent sequences [batch, seq_len, hidden_dim]
            c: Conditioning embedding [batch, seq_len, cond_size] or None

        Returns:
            Reconstructed sequences [batch, seq_len, input_features]
        """
        if c is not None:
            x = torch.cat([x, c], dim=-1)

        seq, _ = self.rnn(x)
        return self.model(seq)


class Generator(nn.Module):
    """
    Generates synthetic latent representations from random noise.

    Transforms random noise into latent space representations that should be
    indistinguishable from embeddings of real data. The Sigmoid activation
    matches the bounded latent space produced by the Embedder.
    """

    def __init__(self, module_name: str, input_features: int, hidden_dim: int, num_layers: int):
        """
        Args:
            module_name: RNN type ('gru' or 'lstm')
            input_features: Dimensionality of noise input (including conditioning)
            hidden_dim: Hidden state dimensionality
            num_layers: Number of RNN layers
        """
        super().__init__()
        assert module_name in ["gru", "lstm"], f"module_name must be 'gru' or 'lstm', got {module_name}"

        rnn_class = nn.GRU if module_name == "gru" else nn.LSTM
        self.rnn = rnn_class(
            input_size=input_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        # Post-processing: bounds output to [0, 1] to match Embedder
        self.model = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor, c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Generate synthetic latent representation from noise.

        Args:
            x: Random noise [batch, seq_len, features]
            c: Conditioning embedding [batch, seq_len, cond_size] or None

        Returns:
            Synthetic latent representation [batch, seq_len, hidden_dim]
        """
        if c is not None:
            x = torch.cat([x, c], dim=-1)

        seq, _ = self.rnn(x)
        return self.model(seq)


class Supervisor(nn.Module):
    """
    Enforces temporal consistency in the latent space.

    Predicts the next latent state given the current state, helping to ensure
    that generated sequences exhibit realistic temporal dynamics. Uses one fewer
    layer than other components for regularization.
    """

    def __init__(self, module_name: str, input_features: int, hidden_dim: int, num_layers: int):
        """
        Args:
            module_name: RNN type ('gru' or 'lstm')
            input_features: Dimensionality of input (hidden_dim + conditioning)
            hidden_dim: Hidden state dimensionality
            num_layers: Number of RNN layers (reduced by 1 for regularization)
        """
        super().__init__()
        assert module_name in ["gru", "lstm"], f"module_name must be 'gru' or 'lstm', got {module_name}"

        rnn_class = nn.GRU if module_name == "gru" else nn.LSTM
        self.rnn = rnn_class(
            input_size=input_features,
            hidden_size=hidden_dim,
            num_layers=num_layers - 1,  # One fewer layer for regularization
            batch_first=True,
        )

        # Post-processing: bounds output to [0, 1]
        self.model = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor, c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Predict next latent states to enforce temporal consistency.

        Args:
            x: Current latent states [batch, seq_len, hidden_dim]
            c: Conditioning embedding [batch, seq_len, cond_size] or None

        Returns:
            Predicted next latent states [batch, seq_len, hidden_dim]
        """
        if c is not None:
            x = torch.cat([x, c], dim=-1)

        seq, _ = self.rnn(x)
        return self.model(seq)


class Discriminator(nn.Module):
    """
    Distinguishes between real and synthetic latent representations.

    Uses a bidirectional RNN to capture both forward and backward temporal
    dependencies, outputting a classification score for each time step indicating
    whether the input is real or fake.
    """

    def __init__(self, module_name: str, hidden_dim: int, num_layers: int):
        """
        Args:
            module_name: RNN type ('gru' or 'lstm')
            hidden_dim: Hidden state dimensionality (including conditioning)
            num_layers: Number of RNN layers
        """
        super().__init__()
        assert module_name in ["gru", "lstm"], f"module_name must be 'gru' or 'lstm', got {module_name}"

        rnn_class = nn.GRU if module_name == "gru" else nn.LSTM
        self.rnn = rnn_class(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,  # Process forward and backward
            batch_first=True,
        )

        # Classification layer (2*hidden_dim due to bidirectionality)
        self.model = nn.Linear(2 * hidden_dim, 1)

    def forward(self, x: torch.Tensor, c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Classify each time step as real or fake.

        Args:
            x: Latent sequences [batch, seq_len, hidden_dim]
            c: Conditioning embedding [batch, seq_len, cond_size] or None

        Returns:
            Classification logits [batch, seq_len, 1]
        """
        if c is not None:
            x = torch.cat([x, c], dim=-1)

        seq, _ = self.rnn(x)
        return self.model(seq)


# ============================================================================
# Loss Functions
# ============================================================================

def discriminator_loss(
    y_real: torch.Tensor,
    y_fake: torch.Tensor,
    y_fake_e: torch.Tensor,
    gamma: float = 1.0,
    label_smoothing: float = 1.0
) -> torch.Tensor:
    """
    Compute discriminator loss with optional label smoothing.

    The discriminator is trained to:
    1. Classify real embeddings as real
    2. Classify generated latents as fake
    3. Classify raw generator outputs as fake

    Args:
        y_real: Discriminator output for real embeddings
        y_fake: Discriminator output for generated latents (after supervisor)
        y_fake_e: Discriminator output for raw generator outputs
        gamma: Weight for y_fake_e loss term
        label_smoothing: Target value for real labels (< 1.0 for smoothing)

    Returns:
        Combined discriminator loss
    """
    # Create target labels (with optional smoothing for real samples)
    valid = torch.full_like(y_real, label_smoothing, dtype=torch.float32, requires_grad=False)
    fake = torch.zeros_like(y_fake, dtype=torch.float32, requires_grad=False)

    # Binary cross-entropy losses
    d_loss_real = nn.BCEWithLogitsLoss()(y_real, valid)
    d_loss_fake = nn.BCEWithLogitsLoss()(y_fake, fake)
    d_loss_fake_e = nn.BCEWithLogitsLoss()(y_fake_e, fake)

    return d_loss_real + d_loss_fake + gamma * d_loss_fake_e


def generator_loss(
    y_fake: torch.Tensor,
    y_fake_e: torch.Tensor,
    h: torch.Tensor,
    h_hat_supervise: torch.Tensor,
    x: torch.Tensor,
    x_hat: torch.Tensor,
    gamma: float = 1.0,
    diversity_weight: float = 0.0,
    variance_weight: float = 100.0
) -> torch.Tensor:
    """
    Compute generator loss combining multiple objectives.

    The generator is trained to:
    1. Fool the discriminator (adversarial loss)
    2. Maintain temporal consistency (supervised loss)
    3. Match moments of real data distribution (variance/mean matching)
    4. Maintain diversity to prevent mode collapse (optional)

    Args:
        y_fake: Discriminator output for generated latents
        y_fake_e: Discriminator output for raw generator outputs
        h: Real embeddings from Embedder
        h_hat_supervise: Predicted next states from Supervisor
        x: Real data
        x_hat: Generated data
        gamma: Weight for y_fake_e adversarial loss
        diversity_weight: Weight for diversity loss (0 to disable)
        variance_weight: Weight for moment matching loss

    Returns:
        Combined generator loss
    """
    # Target labels (ones to fool discriminator)
    fake = torch.ones_like(y_fake, dtype=torch.float32, requires_grad=False)

    # 1. Adversarial losses
    g_loss_u = nn.BCEWithLogitsLoss()(y_fake, fake)
    g_loss_u_e = nn.BCEWithLogitsLoss()(y_fake_e, fake)

    # 2. Temporal consistency loss
    # Enforce h[t+1] ≈ supervisor(h[t]) for realistic dynamics
    g_loss_s = nn.MSELoss()(h[:, 1:, :], h_hat_supervise[:, :-1, :])

    # 3. Moment matching losses
    # Match standard deviation and mean across batch dimension
    g_loss_v1 = torch.mean(torch.abs(torch.std(x_hat, dim=0) - torch.std(x, dim=0)))
    g_loss_v2 = torch.mean(torch.abs(torch.mean(x_hat, dim=0) - torch.mean(x, dim=0)))
    g_loss_v = g_loss_v1 + g_loss_v2

    # 4. Diversity enhancement loss (prevent mode collapse)
    g_loss_diversity = 0.0
    if diversity_weight > 0:
        # Penalize if synthetic data has lower variance than real data
        std_real = torch.std(x, dim=0)
        std_fake = torch.std(x_hat, dim=0)
        g_loss_diversity = torch.mean(torch.relu(std_real - std_fake))

    # Combine all losses with appropriate scaling
    # sqrt(g_loss_s) provides more stable gradients for MSE
    return (
        g_loss_u +
        gamma * g_loss_u_e +
        100 * torch.sqrt(g_loss_s + 1e-8) +  # Epsilon for numerical stability
        variance_weight * g_loss_v +
        diversity_weight * g_loss_diversity
    )


def embedder_loss(x: torch.Tensor, x_tilde: torch.Tensor) -> torch.Tensor:
    """
    Compute reconstruction loss for embedder/recovery networks.

    Ensures that the embedding-recovery process can accurately reconstruct
    the original data, indicating that the latent space preserves essential
    information.

    Args:
        x: Original data
        x_tilde: Reconstructed data

    Returns:
        Scaled reconstruction loss
    """
    # Use sqrt(MSE) for more stable gradients, scaled by 10
    return 10 * torch.sqrt(nn.MSELoss()(x, x_tilde))


def generator_loss_supervised(h: torch.Tensor, h_hat_supervise: torch.Tensor) -> torch.Tensor:
    """
    Compute supervised loss for temporal consistency.

    Used during Phase 2 training to ensure the generator learns realistic
    temporal dynamics before adversarial training begins.

    Args:
        h: Real embeddings
        h_hat_supervise: Predicted next states

    Returns:
        Temporal consistency loss
    """
    return nn.MSELoss()(h[:, 1:, :], h_hat_supervise[:, :-1, :])


# ============================================================================
# Main Model
# ============================================================================

class MCTimeGAN(nn.Module):
    """
    Multi-Conditional TimeGAN for conditional time series generation.

    This model extends the TimeGAN architecture with conditioning capabilities,
    allowing generation of time series that depend on auxiliary variables.
    Training proceeds in three phases:

    Phase 1: Embedding Network Training
        - Train Embedder and Recovery to reconstruct real data
        - Establishes a meaningful latent space

    Phase 2: Supervised Training
        - Train Generator and Supervisor for temporal consistency
        - No adversarial training yet

    Phase 3: Joint Adversarial Training
        - Train all components together with adversarial objectives
        - Generator learns to fool Discriminator while maintaining quality

    The model supports various methodological improvements including gradient
    clipping, label smoothing, differential learning rates, and diversity losses.
    """

    def __init__(
        self,
        module_name: str = "gru",
        input_features: int = 1,
        input_conditions: Optional[int] = None,
        hidden_dim: int = 8,
        num_layers: int = 3,
        epochs: int = 100,
        batch_size: int = 2048,
        learning_rate: float = 1e-3,
        # Optional methodological improvements
        use_gradient_clipping: bool = False,
        gradient_clip_value: float = 5.0,
        use_diversity_loss: bool = False,
        diversity_loss_weight: float = 100.0,
        variance_matching_weight: float = 100.0,
        use_label_smoothing: bool = False,
        label_smoothing_value: float = 0.9,
        use_differential_lr: bool = False,
        lr_g_to_d_ratio: float = 2.5,
    ):
        """
        Initialize Conditional TimeGAN model.

        Args:
            module_name: RNN type ('gru' or 'lstm')
            input_features: Number of features in time series data
            input_conditions: Number of conditioning variables (None for unconditional)
            hidden_dim: Dimensionality of latent space
            num_layers: Number of RNN layers in each component
            epochs: Number of training epochs per phase
            batch_size: Batch size for training
            learning_rate: Base learning rate
            use_gradient_clipping: Whether to clip gradients
            gradient_clip_value: Maximum gradient norm
            use_diversity_loss: Whether to use diversity loss to prevent mode collapse
            diversity_loss_weight: Weight for diversity loss
            variance_matching_weight: Weight for moment matching loss
            use_label_smoothing: Whether to use label smoothing for discriminator
            label_smoothing_value: Target value for real labels (< 1.0)
            use_differential_lr: Whether to use different learning rates for G and D
            lr_g_to_d_ratio: Ratio of generator LR to discriminator LR
        """
        super().__init__()

        # Store hyperparameters
        self.module_name = module_name
        self.input_features = input_features
        self.input_conditions = input_conditions
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.cond_size = 1  # Fixed conditioning embedding size
        self.reproducibility = False  # Set to True for reproducible results

        # Store methodological improvement flags
        self.use_gradient_clipping = use_gradient_clipping
        self.gradient_clip_value = gradient_clip_value
        self.use_diversity_loss = use_diversity_loss
        self.diversity_loss_weight = diversity_loss_weight
        self.variance_matching_weight = variance_matching_weight
        self.use_label_smoothing = use_label_smoothing
        self.label_smoothing_value = label_smoothing_value
        self.use_differential_lr = use_differential_lr
        self.lr_g_to_d_ratio = lr_g_to_d_ratio

        # Initialize tracking variables
        self.fitting_time = None
        self.losses = []

        # Initialize networks (conditional mode only)
        if input_conditions is not None:
            self._initialize_conditional_networks()
            self._initialize_optimizers(learning_rate, use_differential_lr, lr_g_to_d_ratio)
        else:
            raise NotImplementedError("Unconditional mode not implemented in this version")

    def _initialize_conditional_networks(self) -> None:
        """Initialize all neural network components for conditional generation."""
        # Conditioning network
        self.condnet = ConditioningNetwork(self.input_conditions, self.cond_size)

        # Embedder: encodes (data + conditioning) to latent space
        self.embedder = Embedder(
            self.module_name,
            self.input_features + self.cond_size,
            self.hidden_dim,
            self.num_layers
        )

        # Recovery: decodes (latent + conditioning) back to data space
        self.recovery = Recovery(
            self.module_name,
            self.input_features,
            self.hidden_dim + self.cond_size,
            self.num_layers
        )

        # Generator: creates latent from (noise + conditioning)
        self.generator = Generator(
            self.module_name,
            self.input_features + self.cond_size,
            self.hidden_dim,
            self.num_layers
        )

        # Supervisor: enforces temporal consistency in (latent + conditioning)
        self.supervisor = Supervisor(
            self.module_name,
            self.hidden_dim + self.cond_size,
            self.hidden_dim,
            self.num_layers
        )

        # Discriminator: classifies (latent + conditioning) as real/fake
        self.discriminator = Discriminator(
            self.module_name,
            self.hidden_dim + self.cond_size,
            self.num_layers
        )

    def _initialize_optimizers(
        self,
        learning_rate: float,
        use_differential_lr: bool,
        lr_g_to_d_ratio: float
    ) -> None:
        """
        Initialize optimizers for each network component.

        Args:
            learning_rate: Base learning rate
            use_differential_lr: Whether to use different LR for discriminator
            lr_g_to_d_ratio: Ratio of generator LR to discriminator LR
        """
        # Conditioning network optimizer
        self.optimizer_c = torch.optim.Adam(
            self.condnet.parameters(),
            lr=learning_rate,
        )

        # Embedder + Recovery optimizer
        self.optimizer_e = torch.optim.Adam(
            chain(self.embedder.parameters(), self.recovery.parameters()),
            lr=learning_rate,
        )

        # Generator + Supervisor optimizer
        self.optimizer_g = torch.optim.Adam(
            chain(self.generator.parameters(), self.supervisor.parameters()),
            lr=learning_rate,
        )

        # Discriminator optimizer (optionally with different LR)
        lr_d = learning_rate / lr_g_to_d_ratio if use_differential_lr else learning_rate
        self.optimizer_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=lr_d,
        )

        if use_differential_lr:
            print(f"✅ Differential LR enabled: G={learning_rate:.2e}, D={lr_d:.2e} (ratio={lr_g_to_d_ratio:.2f})")

    def _gpu_batches(
        self,
        x_gpu: torch.Tensor,
        c_gpu: Optional[torch.Tensor],
        device: torch.device
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Generate shuffled mini-batches directly from GPU tensors.

        This avoids DataLoader overhead (worker processes, pin_memory, CPU copies)
        by performing all indexing operations on the GPU with zero host↔device traffic.

        Args:
            x_gpu: Data tensor on GPU
            c_gpu: Conditioning tensor on GPU or None
            device: Device to use for tensor operations

        Yields:
            Tuple of (data_batch, condition_batch or None)
        """
        n_samples = x_gpu.shape[0]
        perm = torch.randperm(n_samples, device=device)

        for start in range(0, n_samples, self.batch_size):
            idx = perm[start:start + self.batch_size]
            yield x_gpu[idx], (c_gpu[idx] if c_gpu is not None else None)

    def fit(self, data_train: np.ndarray, **kwargs: np.ndarray) -> None:
        """
        Train the conditional TimeGAN model in three phases.

        Phase 1: Train Embedder and Recovery for reconstruction
        Phase 2: Train Generator and Supervisor for temporal consistency
        Phase 3: Joint adversarial training of all components

        Args:
            data_train: Training data [num_samples, seq_len, features]
            **kwargs: Conditioning variables as keyword arguments
        """
        self.fitting_time = time.time()
        model_device = next(self.parameters()).device

        # Transfer all data to GPU once (eliminates per-batch CPU→GPU transfers)
        data_train = self._to_device(data_train, model_device)
        conditions = self._prepare_conditions(kwargs, model_device) if kwargs else None

        # Phase 1: Embedding Network Training
        self._train_embedding_network(data_train, conditions, model_device)

        # Phase 2: Supervised Training (Temporal Consistency)
        self._train_supervised(data_train, conditions, model_device)

        # Phase 3: Joint Adversarial Training
        self._train_joint(data_train, conditions, model_device)

        self.fitting_time = np.round(time.time() - self.fitting_time, 3)
        print(f"\nFinished Joint Training (Total time: {self.fitting_time}s)")

    def _to_device(self, data: np.ndarray, device: torch.device) -> torch.Tensor:
        """Convert numpy array or tensor to GPU tensor."""
        if isinstance(data, torch.Tensor):
            return data.to(device=device, dtype=torch.float32).detach()
        else:
            return torch.tensor(data, dtype=torch.float32, device=device)

    def _prepare_conditions(self, kwargs: Dict[str, Any], device: torch.device) -> torch.Tensor:
        """Prepare conditioning variables as a single GPU tensor."""
        cpu_conds = []
        for c in kwargs.values():
            if isinstance(c, torch.Tensor):
                cpu_conds.append(c.cpu().numpy())
            else:
                cpu_conds.append(np.asarray(c))
        return torch.tensor(
            np.concatenate(cpu_conds, axis=-1),
            dtype=torch.float32,
            device=device
        )

    def _train_embedding_network(
        self,
        data_train: torch.Tensor,
        conditions: Optional[torch.Tensor],
        device: torch.device
    ) -> None:
        """
        Phase 1: Train Embedder and Recovery for reconstruction.

        Goal: Learn a meaningful latent space that preserves information.
        """
        print("Start Embedding Network Training")

        for epoch, frame in zip(range(self.epochs), cycle(r"-\|/-\|/")):
            self.train()
            loss_e = []

            for x, c in self._gpu_batches(data_train, conditions, device):
                self.optimizer_e.zero_grad()

                # Process conditioning
                conds = self.condnet(c) if c is not None else None

                # Forward pass: encode and reconstruct
                h = self.embedder(x, conds)
                x_tilde = self.recovery(h, conds)

                # Compute reconstruction loss
                e_loss = embedder_loss(x, x_tilde)
                e_loss.backward()
                self.optimizer_e.step()

                loss_e.append(e_loss.item())

            # Print progress
            if (epoch + 1) % (0.1 * self.epochs) == 0:
                print(f"\rEpoch {epoch + 1} of {self.epochs} | loss_e {np.mean(loss_e):12.9f}")
            else:
                print(f"\r{frame}", sep="", end="", flush=True)

        print("Finished Embedding Network Training")

    def _train_supervised(
        self,
        data_train: torch.Tensor,
        conditions: Optional[torch.Tensor],
        device: torch.device
    ) -> None:
        """
        Phase 2: Train Generator and Supervisor for temporal consistency.

        Goal: Learn realistic temporal dynamics before adversarial training.
        """
        print("Start Training with Supervised Loss Only")

        for epoch, frame in zip(range(self.epochs), cycle(r"-\|/-\|/")):
            self.train()
            loss_g = []

            for x, c in self._gpu_batches(data_train, conditions, device):
                self.optimizer_g.zero_grad()

                # Process conditioning
                conds = self.condnet(c) if c is not None else None

                # Forward pass
                h = self.embedder(x, conds)
                h_hat_supervise = self.supervisor(h, conds)

                # Compute temporal consistency loss
                g_loss = generator_loss_supervised(h, h_hat_supervise)
                g_loss.backward()
                self.optimizer_g.step()

                loss_g.append(g_loss.item())

            # Print progress
            if (epoch + 1) % (0.1 * self.epochs) == 0:
                print(f"\rEpoch {epoch + 1} of {self.epochs} | loss_g {np.mean(loss_g):12.9f}")
            else:
                print(f"\r{frame}", sep="", end="", flush=True)

        print("Finished Training with Supervised Loss Only")

    def _train_joint(
        self,
        data_train: torch.Tensor,
        conditions: Optional[torch.Tensor],
        device: torch.device
    ) -> None:
        """
        Phase 3: Joint adversarial training of all components.

        Trains Generator (2 iterations) vs Discriminator (1 iteration) per epoch.
        """
        print("Start Joint Training")

        for epoch, frame in zip(range(self.epochs), cycle(r"-\|/-\|/")):
            # Train Generator and Embedder (2 iterations)
            loss_g, loss_e = self._train_generator_step(data_train, conditions, device)

            # Train Discriminator (1 iteration)
            loss_d = self._train_discriminator_step(data_train, conditions, device)

            # Record losses
            self.losses.append([epoch + 1, np.mean(loss_g), np.mean(loss_e), np.mean(loss_d)])

            # Print progress
            if (epoch + 1) % (0.1 * self.epochs) == 0:
                print(
                    f"\rEpoch {epoch + 1} of {self.epochs} | "
                    f"loss_g {np.mean(loss_g):12.9f} | "
                    f"loss_e {np.mean(loss_e):12.9f} | "
                    f"loss_d {np.mean(loss_d):12.9f}"
                )
            else:
                print(f"\r{frame}", sep="", end="", flush=True)

    def _train_generator_step(
        self,
        data_train: torch.Tensor,
        conditions: Optional[torch.Tensor],
        device: torch.device
    ) -> Tuple[list, list]:
        """
        Perform generator training step (2 iterations).

        Returns:
            Tuple of (generator_losses, embedder_losses)
        """
        loss_g = []
        loss_e = []

        for _ in range(2):
            self.train()

            for x, c in self._gpu_batches(data_train, conditions, device):
                # Generate random noise on GPU
                z = torch.rand(x.shape, dtype=torch.float32, device=device)

                # --- Train Generator ---
                self.optimizer_g.zero_grad()
                self.optimizer_c.zero_grad()

                conds = self.condnet(c) if c is not None else None

                # Forward pass
                h = self.embedder(x, conds)
                e_hat = self.generator(z, conds)
                h_hat = self.supervisor(e_hat, conds)
                h_hat_supervise = self.supervisor(h, conds)
                x_hat = self.recovery(h_hat, conds)

                # Discriminator predictions
                y_fake = self.discriminator(h_hat, conds)
                y_fake_e = self.discriminator(e_hat, conds)

                # Compute generator loss
                g_loss = generator_loss(
                    y_fake, y_fake_e, h, h_hat_supervise, x, x_hat,
                    diversity_weight=self.diversity_loss_weight if self.use_diversity_loss else 0.0,
                    variance_weight=self.variance_matching_weight
                )
                g_loss.backward()

                # Optional gradient clipping
                if self.use_gradient_clipping:
                    params = list(self.generator.parameters()) + list(self.supervisor.parameters())
                    if self.input_conditions:
                        params += list(self.condnet.parameters())
                    nn.utils.clip_grad_norm_(params, max_norm=self.gradient_clip_value)

                self.optimizer_g.step()
                self.optimizer_c.step()
                loss_g.append(g_loss.item())

                # --- Train Embedder ---
                self.optimizer_e.zero_grad()
                self.optimizer_c.zero_grad()

                conds = self.condnet(c) if c is not None else None

                h = self.embedder(x, conds)
                h_hat_supervise = self.supervisor(h, conds)
                x_tilde = self.recovery(h, conds)

                # Combined embedder loss
                embed_loss = embedder_loss(x, x_tilde)
                gen_loss_sup = 0.1 * generator_loss_supervised(h, h_hat_supervise)
                e_loss = embed_loss + gen_loss_sup
                e_loss.backward()

                # Optional gradient clipping
                if self.use_gradient_clipping:
                    params = list(self.embedder.parameters()) + list(self.recovery.parameters())
                    if self.input_conditions:
                        params += list(self.condnet.parameters())
                    nn.utils.clip_grad_norm_(params, max_norm=self.gradient_clip_value)

                self.optimizer_e.step()
                self.optimizer_c.step()
                loss_e.append(e_loss.item())

        return loss_g, loss_e

    def _train_discriminator_step(
        self,
        data_train: torch.Tensor,
        conditions: Optional[torch.Tensor],
        device: torch.device
    ) -> list:
        """
        Perform discriminator training step (1 iteration).

        Returns:
            List of discriminator losses
        """
        self.train()
        loss_d = []

        for x, c in self._gpu_batches(data_train, conditions, device):
            # Generate random noise on GPU
            z = torch.rand(x.shape, dtype=torch.float32, device=device)

            self.optimizer_d.zero_grad()

            conds = self.condnet(c) if c is not None else None

            # Forward pass
            h = self.embedder(x, conds)
            e_hat = self.generator(z, conds)
            h_hat = self.supervisor(e_hat, conds)

            # Discriminator predictions
            y_fake = self.discriminator(h_hat, conds)
            y_real = self.discriminator(h, conds)
            y_fake_e = self.discriminator(e_hat, conds)

            # Compute discriminator loss
            d_loss = discriminator_loss(
                y_real, y_fake, y_fake_e,
                label_smoothing=self.label_smoothing_value if self.use_label_smoothing else 1.0
            )
            loss_d.append(d_loss.item())

            # Only update if loss is significant (prevents overtraining)
            if d_loss > 0.15:
                d_loss.backward()

                # Optional gradient clipping
                if self.use_gradient_clipping:
                    params = list(self.discriminator.parameters())
                    if self.input_conditions:
                        params += list(self.condnet.parameters())
                    nn.utils.clip_grad_norm_(params, max_norm=self.gradient_clip_value)

                self.optimizer_d.step()

        return loss_d

    def transform(self, data_shape: tuple, **kwargs: np.ndarray) -> np.ndarray:
        """
        Generate synthetic time series data.

        Args:
            data_shape: Shape of data to generate [num_samples, seq_len, features]
            **kwargs: Conditioning variables as keyword arguments

        Returns:
            Generated synthetic data as numpy array
        """
        model_device = next(self.parameters()).device

        # Create random noise on GPU
        data_z = torch.rand(
            size=data_shape,
            dtype=torch.float32,
            device=model_device,
            requires_grad=False
        )

        # Prepare conditioning variables
        conditions = None
        if kwargs:
            conditions = self._prepare_conditions(kwargs, model_device)

        # Generate data in a single forward pass
        self.eval()
        with torch.no_grad():
            conds = self.condnet(conditions) if conditions is not None else None
            e_hat = self.generator(data_z, conds)
            h_hat = self.supervisor(e_hat, conds)
            x_hat = self.recovery(h_hat, conds)

        return x_hat.cpu().numpy()
