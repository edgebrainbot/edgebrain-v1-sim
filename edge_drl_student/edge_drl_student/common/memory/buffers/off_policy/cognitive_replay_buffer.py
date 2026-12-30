import torch
import numpy as np
from dataclasses import asdict
from typing import Callable, Dict, Generator, Tuple, Optional

from edge_drl_student.common.memory.buffers import SoloReplayBuffer
from edge_drl_student.common.memory.buffers.base_buffer import BaseBuffer
from edge_drl_student.common.memory.buffers.off_policy.dual_replay_buffer import DualReplayBuffer, ENVELOPE_P
from edge_drl_student.common.memory.samplers.cognitive_sampler import ACTRCognitiveSampler
from edge_drl_student.common.memory.samplers.per_sampler import PERSampler
from edge_drl_student.common.memory.samplers.uniform_sampler import UniformSampler
from edge_drl_student.common.memory.buffers import Transition, TransitionBatch
from edge_drl_student.utils.utils import ActionMode, safety_value


class CognitiveReplayBuffer(DualReplayBuffer):
    def __init__(self, 
                 student_buf_size: int, 
                 student_prefill_size: int,
                 teacher_buf_size: int, 
                 teacher_prefill_size: int,
                 stu_blending_weight: float = 1.0,
                 tea_blending_weight: float = 0.0,
                 obs_dim: int = 12,
                 action_dim: int = 6,
                #  xi_candidates: tuple = (0, 0.2, 0.4, 0.6, 0.8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
                #  xi_candidates: tuple = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0),
                 xi_candidates: tuple = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0),
                 adaptive_xi: bool = True,
                 device: str = "cpu",
                 cognitive_per_weight: float = 0.0,
                 sampling_strategy: str = "truncated_geometric",
                 tg_alpha: float = 10.0,
                 ) -> None:

        super().__init__(
            student_buf_size=student_buf_size,
            student_prefill_size=student_prefill_size,
            teacher_buf_size=teacher_buf_size,
            teacher_prefill_size=teacher_prefill_size,
            sampler=None,
            obs_dim=obs_dim,
            action_dim=action_dim,
            device=device
        )

        
        # Initialize cognitive samplers for both buffers
        self.stu_cognitive_sampler = ACTRCognitiveSampler(
            replay_buf=self.stu_buf,
            fr_weight=0.7,
            sm_weight=0.3,
            xi_candidates=xi_candidates,
            adaptive_xi=adaptive_xi,
            device=device,
            sampling_strategy=sampling_strategy,
            tg_alpha=tg_alpha,
        )
        self.tea_cognitive_sampler = ACTRCognitiveSampler(
            replay_buf=self.tea_buf,
            fr_weight=0.1,
            sm_weight=0.9,
            xi_candidates=xi_candidates,
            adaptive_xi=adaptive_xi,
            device=device,
            sampling_strategy=sampling_strategy,
            tg_alpha=tg_alpha,
        )
        self.stu_per_sampler = PERSampler(self.stu_buf, device=device)
        self.tea_per_sampler = PERSampler(self.tea_buf, device=device)
        if not 0.0 <= cognitive_per_weight <= 1.0:
            raise ValueError("cognitive_per_weight must be between 0 and 1")
        self.cognitive_per_weight = cognitive_per_weight
        self._per_weights = None
        if sampling_strategy not in {"legacy", "truncated_geometric"}:
            raise ValueError(
                "sampling_strategy must be 'legacy' or 'truncated_geometric'"
            )
        self.sampling_strategy = sampling_strategy
        
        self.stu_blending_weight = stu_blending_weight
        self.tea_blending_weight = tea_blending_weight
        
        print("Initialized CognitiveReplayBuffer with cognitive samplers for both student and teacher buffers.")

    def add_transition(self, transition, action_mode):
        if action_mode == ActionMode.STUDENT:
            buf, sampler = self.stu_buf, self.stu_per_sampler
        elif action_mode == ActionMode.TEACHER:
            buf, sampler = self.tea_buf, self.tea_per_sampler
        else:
            raise RuntimeError(f"Unrecognized action mode: {action_mode}")
        if self.sampling_strategy != "truncated_geometric":
            sampler.on_insert(buf.pointer, buf.size)
        super().add_transition(transition, action_mode)

    def sample(self, batch_size: int) -> TransitionBatch:
        """Override sample method to use cognitive sampling strategy.

        Args:
            batch_size (int): The size of the batch to sample.
        Returns:
            A batch of sampled transitions.
        """
        
        # Invalid batch size check
        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")
        elif batch_size > self.stu_buf.size + self.tea_buf.size:
            raise ValueError(
                f"Requested batch size {batch_size} exceeds total stored transitions "
                f"({self.stu_buf.size + self.tea_buf.size})."
            )

        L = batch_size
        if self.last_data_type == ActionMode.STUDENT:
            stu_idx = self.stu_buf.pointer - 1
            self.boundary_obs = self.stu_buf.obs[stu_idx]
            
            # Boundary obs might contain vision features
            if self.boundary_obs.size(0) > 12:
                boundary_state = self.boundary_obs[:12]
            else:
                boundary_state = self.boundary_obs

        elif self.last_data_type == ActionMode.TEACHER:
            tea_idx = self.tea_buf.pointer - 1
            self.boundary_obs = self.tea_buf.obs[tea_idx]
            
            # Boundary obs might contain vision features
            if self.boundary_obs.size(0) > 12:
                boundary_state = self.boundary_obs[:12]
            else:
                boundary_state = self.boundary_obs
        else:
            raise RuntimeError(f"Unknown action type pointer: {self.last_data_type}")

        Vs = safety_value(boundary_state[2:].cpu().numpy(), ENVELOPE_P) * 0.01

        # Batch size for PHY-Teacher Buffer
        # tea_batch_size = max(min(L - 1, int(L * Vs)), 1)
        
        tea_batch_size = 10 # 150

        # Teacher samples are optional until its buffer is ready.
        tea_batch_size = (
            min(tea_batch_size, L, self.tea_buf.size)
            if self.tea_buf.is_ready else 0
        )

        # Fill the rest of the batch with student samples.
        stu_batch_size = L - tea_batch_size
        
        # Clear indices for skipped samplers so score updates use this batch only.
        self.stu_cognitive_sampler._last_indices = None
        self.tea_cognitive_sampler._last_indices = None

        # In legacy mode, ACT-R selection updates the blended action before PER
        # draws the training batch. Truncated Geometric fetches do both at once.
        if self.sampling_strategy == "legacy":
            if stu_batch_size > 0:
                self.stu_cognitive_sampler.fetch(
                    self.boundary_obs,
                    min(stu_batch_size, self.stu_buf.size),
                    self.stu_buf.size,
                )
            if tea_batch_size > 0:
                self.tea_cognitive_sampler.fetch(
                    self.boundary_obs, tea_batch_size, self.tea_buf.size
                )

        def sample_mixed(
            cognitive_sampler,
            per_sampler,
            size,
            count,
        ):
            if count == 0:
                return None
            if self.sampling_strategy == "truncated_geometric":
                batch = cognitive_sampler.fetch(self.boundary_obs, count, size)
                per_sampler.last_indices = None
                per_sampler.last_weights = torch.ones(
                    count, dtype=torch.float32, device=self.device
                )
                return batch

            per_probs = per_sampler.get_probabilities(size)
            mixed_probs = cognitive_sampler.mix_per_probabilities(
                per_probs, self.cognitive_per_weight, per_sampler.eps
            )
            return per_sampler.fetch(
                self.boundary_obs, count, size, mixed_probs
            )


        stu_batch = sample_mixed(
            self.stu_cognitive_sampler,
            self.stu_per_sampler,
            self.stu_buf.size,
            stu_batch_size,
        )
        tea_batch = sample_mixed(
            self.tea_cognitive_sampler,
            self.tea_per_sampler,
            self.tea_buf.size,
            tea_batch_size,
        )
        self.stu_per_sampler.last_indices = self.stu_per_sampler.last_indices if stu_batch_size else None
        self.tea_per_sampler.last_indices = self.tea_per_sampler.last_indices if tea_batch_size else None
        if self.sampling_strategy == "truncated_geometric":
            self._per_weights = torch.ones(
                batch_size, dtype=torch.float32, device=self.device
            )
        else:
            self._per_weights = torch.cat([
                sampler.get_weights()
                for sampler, n in (
                    (self.stu_per_sampler, stu_batch_size),
                    (self.tea_per_sampler, tea_batch_size),
                )
                if n > 0
            ])

        print(f"stu_batch_size: {stu_batch_size}, tea_batch_size: {tea_batch_size}")

        # print(f"stu_batch: {stu_batch}, tea_batch: {tea_batch}")

        stu_dict = asdict(stu_batch) if stu_batch is not None else None
        tea_dict = asdict(tea_batch) if tea_batch is not None else None
        
        # if tea_batch_size == 1:
        #     print(f"tea_batch: {tea_batch}")
        #     print(f"tea_dict: {tea_dict}")

        # Merge two batches safely
        merged_dict = {}
        keys = stu_dict.keys() if stu_dict is not None else tea_dict.keys()
        
        for k in keys:
            # Get non-None values
            vals = [b[k] for b in (stu_dict, tea_dict) if b is not None and b[k] is not None]

            # Case 1: Both batches have None for this key, e.g., info
            if len(vals) == 0:
                merged_dict[k] = None
                continue

            # Case 2: If not a Tensor (e.g., info has a value)
            if not isinstance(vals[0], torch.Tensor):
                merged_dict[k] = vals[0]
                continue

            # Case 3: Tensor → concat
            merged_dict[k] = torch.cat(vals, dim=0)

        return TransitionBatch(**merged_dict)
    
    
    # added for per
    def update_critic_scores(self, critic_loss_per_sample):
        if self.sampling_strategy == "truncated_geometric":
            return
        critic_loss_per_sample = (
            critic_loss_per_sample.detach().reshape(-1)
        )
        stu_indices = self.stu_per_sampler.get_indices()
        tea_indices = self.tea_per_sampler.get_indices()
        stu_n = 0 if stu_indices is None else len(stu_indices)
        tea_n = 0 if tea_indices is None else len(tea_indices)
        if stu_n > 0:
            self.stu_per_sampler.update(
                stu_indices,
                td_errors=critic_loss_per_sample[:stu_n]
            )
        if tea_n > 0:
            self.tea_per_sampler.update(
                tea_indices,
                td_errors=critic_loss_per_sample[stu_n:stu_n + tea_n]
            )

    def get_per_weights(self):
        return self._per_weights

    def get_weighted_blended_action(self) -> torch.Tensor:
        """Get the weighted blended action from both cognitive samplers.

        Returns:
            torch.Tensor: The last blended action.
        """
        stu_action = self.stu_cognitive_sampler.get_blending_action()
        tea_action = self.tea_cognitive_sampler.get_blending_action()
        
        if stu_action is None and tea_action is None:
            return None
        elif stu_action is None:
            return tea_action
        elif tea_action is None:
            return stu_action
        else:
            # blended_action = (self.stu_blending_weight * stu_action +
            #                   self.tea_blending_weight * tea_action)
            blended_action = stu_action
            return blended_action
