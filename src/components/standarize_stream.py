import torch
import torch.nn as nn
import numpy as np
from typing import Tuple


class ValueNorm(nn.Module):
    """Debiased EMA value normalization (on-policy ValueNorm)."""
    def __init__(
        self,
        input_shape: Tuple[int, ...] = (1,),
        beta: float = 0.99999,
        epsilon: float = 1e-5,
        device: str = "cpu",
    ):
        super(ValueNorm, self).__init__()
        self.input_shape = input_shape
        self.beta = beta
        self.epsilon = epsilon

        self.running_mean = nn.Parameter(
            torch.zeros(input_shape, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        self.running_mean_sq = nn.Parameter(
            torch.zeros(input_shape, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        self.debiasing_term = nn.Parameter(
            torch.tensor(0.0, dtype=torch.float32, device=device),
            requires_grad=False,
        )

    def reset_parameters(self):
        self.running_mean.zero_()
        self.running_mean_sq.zero_()
        self.debiasing_term.zero_()

    def running_mean_var(self):
        debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        debiased_mean_sq = self.running_mean_sq / self.debiasing_term.clamp(min=self.epsilon)
        debiased_var = (debiased_mean_sq - debiased_mean ** 2).clamp(min=1e-2)
        return debiased_mean, debiased_var

    @torch.no_grad()
    def update(self, input_vector):
        if isinstance(input_vector, np.ndarray):
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.float()

        batch_mean = input_vector.mean()
        batch_sq_mean = (input_vector ** 2).mean()

        weight = self.beta

        self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))
        self.running_mean_sq.mul_(weight).add_(batch_sq_mean * (1.0 - weight))
        self.debiasing_term.mul_(weight).add_(1.0 * (1.0 - weight))

    def normalize(self, input_vector):
        if isinstance(input_vector, np.ndarray):
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.float()

        mean, var = self.running_mean_var()
        return (input_vector - mean) / torch.sqrt(var)

    def denormalize(self, input_vector):
        if isinstance(input_vector, np.ndarray):
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.float()

        mean, var = self.running_mean_var()
        return input_vector * torch.sqrt(var) + mean


class RunningMeanStd:
    """Welford running statistics, retained for compatibility."""
    def __init__(self, epsilon: float = 1e-4, shape: Tuple[int, ...] = (), device="cpu"):
        self.mean = torch.zeros(shape, dtype=torch.float32, device=device)
        self.var = torch.ones(shape, dtype=torch.float32, device=device)
        self.count = epsilon
        self.epsilon = epsilon
        self.device = device

    def update(self, arr, mask=None):
        if not isinstance(arr, torch.Tensor):
            arr = torch.tensor(arr, dtype=torch.float32, device=self.device)
        batch = arr.reshape(-1, arr.shape[-1])
        if mask is not None:
            if not isinstance(mask, torch.Tensor):
                mask = torch.tensor(mask, dtype=torch.float32, device=self.device)
            mask = mask.reshape(-1)
            batch = batch[mask > 0.5]
        if batch.shape[0] < 1:
            return
        batch_mean = torch.mean(batch, dim=0)
        batch_var = torch.var(batch, dim=0)
        batch_count = batch.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count: int):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = (
            m_a
            + m_b
            + torch.square(delta)
            * self.count
            * batch_count
            / (self.count + batch_count)
        )
        new_var = m_2 / (self.count + batch_count)
        new_count = batch_count + self.count
        self.mean = new_mean
        self.var = new_var
        self.count = new_count

    def normalize(self, batch):
        if not isinstance(batch, torch.Tensor):
            batch = torch.tensor(batch, dtype=torch.float32, device=self.device)
        return (batch - self.mean) / torch.sqrt(self.var + self.epsilon)

    def denormalize(self, batch):
        if not isinstance(batch, torch.Tensor):
            batch = torch.tensor(batch, dtype=torch.float32, device=self.device)
        return batch * torch.sqrt(self.var + self.epsilon) + self.mean
