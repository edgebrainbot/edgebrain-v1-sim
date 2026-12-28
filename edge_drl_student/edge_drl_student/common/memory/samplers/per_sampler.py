import torch
import numpy as np

from .base_sampler import BaseSampler


class PERSampler(BaseSampler):

    def __init__(
        self,
        replay_buf,
        alpha: float = 0.6,
        beta: float = 0.4,
        eps: float = 1e-6,
        device: str = "cpu",
    ):
        self.replay_buf = replay_buf
        super().__init__(replay_buf.buffer_size)

        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.device = device

        # Every transition has one priority.
        self.priorities = torch.ones(
            replay_buf.buffer_size,
            dtype=torch.float32,
            device=device,
        )

        self.last_indices = None
        self.last_weights = None


    def get_probabilities(self, valid_size: int):
        if not 0 < valid_size <= self.replay_buf.buffer_size:
            raise ValueError("valid_size must be within the replay buffer capacity")
        probs = self.priorities[:valid_size].pow(self.alpha)
        return probs / probs.sum()

    def fetch(
        self,
        plant_state: torch.Tensor,
        batch_size: int,
        valid_size: int,
        probabilities: torch.Tensor = None,
    ):

        if valid_size <= 0:
            raise ValueError("Cannot fetch from an empty buffer.")

        probs = self.get_probabilities(valid_size) if probabilities is None else probabilities
        if probs.shape != (valid_size,) or not torch.isfinite(probs).all() or (probs < 0).any() or probs.sum() <= 0:
            raise ValueError("probabilities must be a finite, nonnegative vector of valid_size")
        probs = probs / probs.sum()

        # Independent draws make the usual PER importance weights applicable.
        replacement = True

        indices = torch.multinomial(
            probs,
            batch_size,
            replacement=replacement,
        )

        # Importance-sampling weights:
        # w_i = (N * P(i))^(-beta)
        weights = (
            valid_size * probs[indices]
        ).pow(-self.beta)

        weights = weights / weights.max()

        self.last_indices = indices
        self.last_weights = weights

        batch_samples = self.replay_buf.gather(indices)

        return batch_samples


    def update(self, indices, td_errors, **kwargs):

        if isinstance(indices, np.ndarray):
            indices = torch.as_tensor(
                indices,
                dtype=torch.long,
                device=self.device,
            )
        else:
            indices = indices.to(self.device)

        if not torch.is_tensor(td_errors):
            td_errors = torch.tensor(
                td_errors,
                dtype=torch.float32,
                device=self.device,
            )

        td_errors = td_errors.detach().abs().flatten()

        # p_i = |delta_i| + epsilon
        self.priorities[indices] = td_errors + self.eps


    def get_weights(self):
        return self.last_weights

    def on_insert(self, index, valid_size):
        """Give new transitions the highest current priority."""
        priority = self.priorities[:valid_size].max() if valid_size else 1.0
        self.priorities[index] = priority


    def get_indices(self):
        return self.last_indices
