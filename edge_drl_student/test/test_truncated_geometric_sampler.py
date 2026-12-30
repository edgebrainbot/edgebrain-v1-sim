import math
from types import SimpleNamespace

import torch

from edge_drl_student.common.memory.samplers import TruncatedGeometricSampler
from edge_drl_student.common.memory.samplers.cognitive_sampler import (
    ACTRCognitiveSampler,
)
from edge_drl_student.common.memory.buffers.off_policy import (
    cognitive_replay_buffer,
)
from edge_drl_student.utils.utils import ExperimentRunType


def make_buffer(capacity, pointer=0):
    return SimpleNamespace(buffer_size=capacity, pointer=pointer)


class CognitiveSamplerBuffer:
    def __init__(self, capacity):
        self.buffer_size = capacity
        self.size = capacity
        self.pointer = 0
        self.action_dim = 1
        self.actions = torch.arange(
            capacity, dtype=torch.float32
        ).unsqueeze(-1)

    def gather(self, indices):
        return indices


def test_alpha_zero_uniform_sampling():
    capacity = 9
    sampler = TruncatedGeometricSampler(
        make_buffer(capacity), alpha=0.0
    )

    torch.manual_seed(7)
    indices = sampler.fetch(
        batch_size=90_000, valid_size=capacity
    )
    counts = (
        torch.bincount(indices, minlength=capacity).float() / indices.numel()
    )

    assert indices.min() >= 0
    assert indices.max() < capacity
    assert torch.all(torch.abs(counts - 1.0 / capacity) < 0.01)


def test_positive_alpha_distribution():
    capacity = 11
    alpha = 10.0
    sampler = TruncatedGeometricSampler(
        make_buffer(capacity), alpha=alpha
    )

    torch.manual_seed(12)
    indices = sampler.fetch(batch_size=160_000, valid_size=capacity)
    observed = (
        torch.bincount(indices, minlength=capacity).float() / indices.numel()
    )

    k = alpha / (capacity - 1)
    weights = torch.pow(2.0, k * torch.arange(capacity, dtype=torch.float64))
    expected = (weights / weights.sum()).float()

    assert torch.all(torch.abs(observed - expected) < 0.006)
    assert observed[-1] > observed[0]


def test_circular_buffer_index_mapping():
    capacity = 8
    pointer = 3  # physical slot 3 is the oldest transition after wraparound
    sampler = TruncatedGeometricSampler(
        make_buffer(capacity, pointer), alpha=0.0
    )

    torch.manual_seed(3)
    physical_indices = sampler.fetch(batch_size=2_000, valid_size=capacity)
    logical_indices = (physical_indices - pointer) % capacity

    counts = (
        torch.bincount(logical_indices, minlength=capacity).float()
        / len(logical_indices)
    )
    assert torch.all(torch.abs(counts - 1.0 / capacity) < 0.04)


def test_partial_buffer_index_mapping():
    sampler = TruncatedGeometricSampler(
        make_buffer(capacity=10, pointer=4), alpha=0.0
    )

    torch.manual_seed(4)
    indices = sampler.fetch(batch_size=1_000, valid_size=4)

    assert indices.min() >= 0
    assert indices.max() < 4


def test_invalid_parameters_and_sizes():
    for alpha in (-1.0, math.inf, math.nan):
        try:
            TruncatedGeometricSampler(make_buffer(8), alpha=alpha)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid alpha must be rejected")

    sampler = TruncatedGeometricSampler(make_buffer(8))
    invalid_sizes = ((0, 4), (2, 0), (2, 9))
    for batch_size, valid_size in invalid_sizes:
        try:
            sampler.fetch(batch_size=batch_size, valid_size=valid_size)
        except ValueError:
            pass
        else:
            raise AssertionError(
                "invalid sampling sizes must be rejected"
            )


def test_standalone_run_mode_exists():
    assert ExperimentRunType["TRUNCATED_GEOMETRIC"]


def test_cognitive_sampler_defaults_to_truncated_geometric():
    capacity = 9
    alpha = 10.0
    sampler = ACTRCognitiveSampler(
        CognitiveSamplerBuffer(capacity),
        tg_alpha=alpha,
    )

    torch.manual_seed(19)
    indices = sampler.fetch(
        plant_state=torch.zeros(1),
        batch_size=100_000,
        valid_size=capacity,
    )
    observed = (
        torch.bincount(indices, minlength=capacity).float() / indices.numel()
    )

    k = alpha / (capacity - 1)
    weights = torch.pow(2.0, k * torch.arange(capacity, dtype=torch.float64))
    expected = (weights / weights.sum()).float()
    assert torch.all(torch.abs(observed - expected) < 0.006)
    assert sampler.last_sampling_scores is None
    assert torch.isfinite(sampler.get_blending_action()).all()


def test_cognitive_replay_buffer_configures_both_samplers():
    replay_buffer = cognitive_replay_buffer.CognitiveReplayBuffer(
        student_buf_size=8,
        student_prefill_size=1,
        teacher_buf_size=4,
        teacher_prefill_size=1,
        obs_dim=12,
        action_dim=6,
        tg_alpha=8.0,
    )

    student_sampler = replay_buffer.stu_cognitive_sampler
    teacher_sampler = replay_buffer.tea_cognitive_sampler
    assert student_sampler.sampling_strategy == "truncated_geometric"
    assert teacher_sampler.sampling_strategy == "truncated_geometric"
    assert student_sampler.truncated_geometric_sampler.alpha == 8.0
    assert teacher_sampler.truncated_geometric_sampler.alpha == 8.0
