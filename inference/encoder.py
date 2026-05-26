"""
Neural encoders for biomarker data and residual patterns.

Neural networks are tools for computing likelihoods and extracting
features — they are NOT the source of scientific reasoning.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from PINNs.core.types import ExperimentalObservation


class BiomarkerEncoder(nn.Module):
    """
    Encoder that maps raw biomarker time series into a latent representation
    suitable for mechanistic inference.

    Architecture: 1D CNN + LSTM for temporal feature extraction.
    The latent space is designed to be interpretable with respect to
    aggregation phases (lag, growth, plateau).
    """

    def __init__(self, input_dim: int = 1, latent_dim: int = 16,
                 hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Temporal convolution for local feature extraction
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim // 2, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_dim // 2, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # LSTM for long-range temporal dependencies
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers,
                           batch_first=True, bidirectional=True)

        # Project to latent space
        self.fc = nn.Linear(hidden_dim * 2, latent_dim)

        # Uncertainty head: predicts log-variance of each latent dimension
        self.uncertainty_head = nn.Linear(hidden_dim * 2, latent_dim)

    def forward(self, times: torch.Tensor, measurements: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            times: (T,) time points
            measurements: (T, input_dim) or (T,) measurement values

        Returns:
            latent_mean: (latent_dim,) latent representation
            latent_logvar: (latent_dim,) log-variance (uncertainty)
        """
        if measurements.dim() == 1:
            measurements = measurements.unsqueeze(1)  # (T, 1)

        # Conv expects (batch, channels, length)
        x = measurements.unsqueeze(0).transpose(1, 2)  # (1, input_dim, T)
        x = self.conv_layers(x)  # (1, hidden_dim, T)
        x = x.transpose(1, 2)  # (1, T, hidden_dim)

        # LSTM
        lstm_out, _ = self.lstm(x)  # (1, T, hidden_dim*2)

        # Global average pooling over time
        pooled = lstm_out.mean(dim=1)  # (1, hidden_dim*2)

        latent_mean = self.fc(pooled).squeeze(0)  # (latent_dim,)
        latent_logvar = self.uncertainty_head(pooled).squeeze(0)

        return latent_mean, latent_logvar

    def encode_observations(self, observations: List[ExperimentalObservation]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a list of experimental observations."""
        times = torch.tensor([obs.time for obs in observations])
        measurements = torch.stack([obs.measurement for obs in observations])
        return self.forward(times, measurements)


class ResidualEncoder(nn.Module):
    """
    Encoder that maps residual patterns to mechanistic hypothesis features.

    Learns to classify residual structures into mechanistic signatures
    (e.g., autocorrelation pattern → secondary nucleation suggestion).
    """

    def __init__(self, max_lag: int = 10, n_mechanisms: int = 6):
        super().__init__()
        self.max_lag = max_lag

        # Input: autocorrelation coefficients + residual statistics
        input_dim = max_lag + 3  # lags + mean, std, skewness

        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, n_mechanisms)
        )

        # Output is log-probabilities over mechanism classes

    def compute_features(self, residuals: torch.Tensor) -> torch.Tensor:
        """Compute autocorrelation and statistical features from residuals."""
        n = len(residuals)
        features = []

        # Mean, std, skewness
        features.append(residuals.mean().item())
        features.append(residuals.std().item())
        if residuals.std() > 1e-8:
            skew = torch.mean(((residuals - residuals.mean()) / residuals.std()) ** 3).item()
        else:
            skew = 0.0
        features.append(skew)

        # Autocorrelation lags
        for lag in range(1, min(self.max_lag + 1, n)):
            c = torch.corrcoef(torch.stack([
                residuals[:-lag] if lag > 0 else residuals,
                residuals[lag:]
            ]))[0, 1] if n > lag else torch.tensor(0.0)
            features.append(c.item() if not torch.isnan(c) else 0.0)

        # Pad if needed
        while len(features) < self.max_lag + 3:
            features.append(0.0)

        return torch.tensor(features, dtype=torch.float32)

    def forward(self, residuals: torch.Tensor) -> torch.Tensor:
        """
        Returns log-probabilities over mechanism classes.
        """
        features = self.compute_features(residuals)
        logits = self.network(features)
        return torch.log_softmax(logits, dim=0)
