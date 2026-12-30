import math

import torch

from .base_sampler import BaseSampler


class TruncatedGeometricSampler(BaseSampler):
    """Sample replay transitions with the paper's truncated-geometric bias.

    The probability mass increases geometrically from the oldest logical
    transition to the newest. Sampling uses the paper's inverse-CDF expression
    and maps logical indices through a circular buffer's write pointer.
    """

    def __init__(self, replay_buf, alpha: float = 10.0, device: str = "cpu"):
        if not math.isfinite(alpha) or alpha < 0.0:
            raise ValueError("alpha must be a finite, nonnegative value")
        self.replay_buf = replay_buf
        self.alpha = float(alpha)
        self.device = torch.device(device)
        super().__init__(replay_buf.buffer_size)

    def fetch(self, batch_size: int, valid_size: int) -> torch.Tensor:
        """Return physical replay-buffer indices, sampled with replacement."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not 0 < valid_size <= self.buffer_size:
            raise ValueError(
                "valid_size must be within the replay buffer capacity"
            )

        k = self.alpha / max(self.buffer_size - 1, 1)
        if valid_size == 1 or k == 0.0 or self.buffer_size == 1:
            logical_indices = torch.randint(
                valid_size,
                (batch_size,),
                device=self.device,
            )
        else:
            # Use float64 for the inverse CDF: alpha/(capacity-1) is small for
            # large replay buffers, where float32 loses precision in 2**k - 1.
            log_base = k * math.log(2.0)
            u = torch.rand(batch_size, dtype=torch.float64, device=self.device)
            exponent = log_base * valid_size

            if exponent > 50.0:
                log_expm1 = exponent + math.log1p(-math.exp(-exponent))
            else:
                log_expm1 = math.log(math.expm1(exponent))

            log_u = torch.where(
                u > 0.0,
                torch.log(u),
                torch.full_like(u, -torch.inf),
            )
            log_inverse_cdf_argument = torch.logaddexp(
                torch.zeros_like(u),
                log_u + log_expm1,
            )

            # Invert the CDF of p(i) proportional to base**i. The paper's
            # Appendix B.1 listing includes an additional -1 shift that
            # conflicts with that stated distribution and its 0-based indexing;
            # use the distribution-consistent inverse CDF here.
            logical_indices = torch.floor(
                log_inverse_cdf_argument / log_base
            ).to(torch.long).clamp_(0, valid_size - 1)

        # A full circular buffer is stored newest-write-next, while the paper
        # defines index zero as oldest. Convert chronological indices to slots.
        offset = 0
        if (
            valid_size == self.replay_buf.buffer_size
            and valid_size == self.buffer_size
        ):
            offset = int(self.replay_buf.pointer)
        return (logical_indices + offset) % self.buffer_size

    def update(self, indices: torch.Tensor, **kwargs):
        """The truncated-geometric distribution has no learned priorities."""
        return None
