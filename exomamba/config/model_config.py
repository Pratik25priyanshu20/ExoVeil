"""Model hyperparameter configuration."""

from dataclasses import dataclass, field


@dataclass
class MambaConfig:
    """Configuration for Mamba backbone layers."""
    d_model: int = 128
    n_layers: int = 5
    state_dim: int = 64
    expand_factor: int = 2
    dt_rank: str = "auto"
    dropout: float = 0.1


@dataclass
class AttentionConfig:
    """Configuration for sparse attention layers."""
    n_layers: int = 1
    n_heads: int = 8
    window_size: int = 201
    dropout: float = 0.1


@dataclass
class MultiScaleConfig:
    """Configuration for multi-scale Mamba processing."""
    scales: list[int] = field(default_factory=lambda: [1, 4, 16])
    fusion_method: str = "concat_project"  # "concat_project" or "add"


@dataclass
class DetrendingConfig:
    """Configuration for learned detrending module."""
    enabled: bool = True
    n_layers: int = 1
    downsample_factor: int = 16


@dataclass
class OutputConfig:
    """Configuration for dual-head output."""
    prediction_head: bool = True
    variance_head: bool = True  # aleatoric UQ
    log_var_min: float = -10.0
    log_var_max: float = 5.0


@dataclass
class ModelConfig:
    """Complete model configuration."""
    # Architecture
    d_model: int = 128
    mamba: MambaConfig = field(default_factory=MambaConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    multi_scale: MultiScaleConfig = field(default_factory=MultiScaleConfig)
    detrending: DetrendingConfig = field(default_factory=DetrendingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    # Training
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 100
    early_stopping_patience: int = 10
    scheduler: str = "cosine"  # "cosine" or "plateau"
    gradient_clip: float = 1.0

    # UQ
    mc_dropout_samples: int = 50
    dropout_rate: float = 0.1

    # Reproducibility
    seed: int = 42
