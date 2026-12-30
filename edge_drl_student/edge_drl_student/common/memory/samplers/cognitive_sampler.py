import time
import torch
import numpy as np
from typing import Tuple

from edge_drl_student.common.memory.buffers.base_buffer import Transition
from edge_drl_student.common.memory.buffers.off_policy.dual_replay_buffer import DualReplayBuffer
from edge_drl_student.common.memory.buffers import SoloReplayBuffer
from edge_drl_student.common.memory.samplers.truncated_geometric_sampler import (
    TruncatedGeometricSampler,
)
from edge_drl_student.utils.utils import ActionMode
from .base_sampler import BaseSampler


class ACTRCognitiveSampler(BaseSampler):
    """
    ACTRCognitiveSampler
    ---------------
    Select replay batches with ACT-R cognitive sampling or Truncated Geometric.
    The ACT-R strategy combines frequency, recency, and state similarity.
    ---------------
    """

    def __init__(self, 
                 replay_buf: SoloReplayBuffer,
                 obs_weight: float = 0.9,
                 action_weight: float = 0.1,
                 family_criteria: float = 0.15,        # default 0.5
                 family_number: int = 55,              # default 55
                 memory_decay_factor: float = -0.01,   # default -0.5
                #  memory_decay_factor: float = -10.0,   # default -0.5
                 fr_weight: float = 0.0,
                 sm_weight: float = 1.0,
                 critic_weight: float = 1.0, 
                 blending_size: int = 5,  #good: 10, 20
                #  xi_candidates: tuple = (0, 0.2, 0.4, 0.6, 0.8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
                #  xi_candidates: tuple = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0),
                 xi_candidates: tuple = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0),
                 adaptive_xi: bool = True,
                 device: str = "cpu",
                 sampling_strategy: str = "truncated_geometric",
                 tg_alpha: float = 10.0):
        
        self.replay_buf = replay_buf
        super().__init__(replay_buf.buffer_size)
        
        self.obs_weight = obs_weight
        self.action_weight = action_weight
        self.family_number = family_number
        self.family_criteria = family_criteria
        self.blending_size = blending_size
        self.memory_decay_factor = memory_decay_factor
        
        self.fr_weight = fr_weight         # frequency + recency weight
        self.sm_weight = sm_weight         # similarity weight
        self.critic_weight = critic_weight # per weight
        self.adaptive_xi = adaptive_xi
        if sampling_strategy not in {"legacy", "truncated_geometric"}:
            raise ValueError(
                "sampling_strategy must be 'legacy' or 'truncated_geometric'"
            )
        self.sampling_strategy = sampling_strategy
        self.truncated_geometric_sampler = None
        if sampling_strategy == "truncated_geometric":
            self.truncated_geometric_sampler = TruncatedGeometricSampler(
                replay_buf, alpha=tg_alpha, device=device
            )

        candidate_weights = torch.as_tensor(
            xi_candidates,
            dtype=torch.float32,
            device=device,
        )
        if candidate_weights.numel() == 0:
            raise ValueError("xi_candidates must be nonempty.")
        if not torch.isfinite(candidate_weights).all():
            raise ValueError("xi_candidates must contain only finite values.")
        self.xi_candidates = candidate_weights

        self.last_xi = candidate_weights[0].detach().clone()
        self.last_mean_similarity = None
        self.last_mean_temporal_penalty = None
        self.last_objective = None
        self.last_candidate_objectives = None
        self.last_candidate_similarities = None
        self.last_candidate_temporal_penalties = None
        self.last_candidate_temporal_penalties = None
        self.last_pareto_mask = None
        self.last_normalized_similarity_error = None
        self.last_normalized_temporal_error = None
         
        self.device = device

        # for per 
        self.critic_scores = torch.zeros(
            self.replay_buf.buffer_size,
            device=self.device
        )
        self._last_indices = None
        self.last_sampling_scores = None

        self._last_blending_action = torch.zeros(
            self.replay_buf.action_dim, dtype=self.replay_buf.actions.dtype, device=self.device
        )


        self._last_time = time.time()

    @torch.no_grad()
    def select_adaptive_batch(
        self,
        similarity: torch.Tensor,
        fr_activation: torch.Tensor,
        temporal_penalty: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """Select the top-L batch using Corollary 3.1's adaptive-xi rule."""
        n = similarity.numel()
        if fr_activation.shape != similarity.shape:
            raise ValueError("fr_activation must have the same shape as similarity")
        if temporal_penalty.shape != similarity.shape:
            raise ValueError("temporal_penalty must have the same shape as similarity")
        if not 1 <= batch_size <= n:
            raise ValueError("batch_size must be between 1 and the replay size")

        candidate_similarity = self.xi_candidates[:, None] * similarity[None, :]
        ranks = candidate_similarity + fr_activation[None, :]
        candidate_batches = torch.topk(ranks, k=batch_size, dim=1, sorted=False).indices

        mean_similarity = similarity[candidate_batches].mean(dim=1)
        mean_temporal_penalty = temporal_penalty[candidate_batches].mean(dim=1)

        # Algorithm 2: exclude candidates dominated in (s, q).
        tolerance = 1e-8
        dominated = torch.zeros(
            mean_similarity.numel(),
            dtype=torch.bool,
            device=self.device,
        )
        for candidate_index in range(mean_similarity.numel()):
            has_better_similarity = (
                mean_similarity >= mean_similarity[candidate_index] - tolerance
            )
            has_better_temporal_penalty = (
                mean_temporal_penalty <= mean_temporal_penalty[candidate_index] + tolerance
            )
            is_strictly_better = (
                (mean_similarity > mean_similarity[candidate_index] + tolerance)
                | (mean_temporal_penalty < mean_temporal_penalty[candidate_index] - tolerance)
            )
            dominated[candidate_index] = (
                has_better_similarity
                & has_better_temporal_penalty
                & is_strictly_better
            ).any()

        pareto_mask = ~dominated

        s_denominator = mean_similarity.max() - mean_similarity.min()
        if s_denominator > tolerance:
            normalized_similarity_error = (
                mean_similarity.max() - mean_similarity
            ) / s_denominator
        else:
            normalized_similarity_error = torch.zeros_like(mean_similarity)

        q_denominator = mean_temporal_penalty.max() - mean_temporal_penalty.min()
        if q_denominator > tolerance:
            normalized_temporal_error = (
                mean_temporal_penalty - mean_temporal_penalty.min()
            ) / q_denominator
        else:
            normalized_temporal_error = torch.zeros_like(mean_temporal_penalty)

        minimax_error = torch.maximum(
            normalized_similarity_error,
            normalized_temporal_error,
        )

        pareto_indices = torch.where(pareto_mask)[0]
        best_pareto_position = minimax_error[pareto_indices].argmin()
        best = pareto_indices[best_pareto_position]

        self.last_xi = self.xi_candidates[best].detach().clone()
        self.last_mean_similarity = mean_similarity[best].detach().clone()
        self.last_mean_temporal_penalty = mean_temporal_penalty[best].detach().clone()
        self.last_objective = minimax_error[best].detach().clone()
        self.last_candidate_objectives = minimax_error.detach().clone()
        self.last_candidate_similarities = mean_similarity.detach().clone()
        self.last_candidate_temporal_penalties = mean_temporal_penalty.detach().clone()
        self.last_pareto_mask = pareto_mask.detach().clone()
        self.last_normalized_similarity_error = normalized_similarity_error.detach().clone()
        self.last_normalized_temporal_error = normalized_temporal_error.detach().clone()

        # print(
        #     f"Adaptive xi: {self.last_xi.item():.6f}"
        #     f" | sm_score mean={similarity.mean().item():.6f}"
        #     f" | fr_score mean={fr_activation.mean().item():.6f}"
        # )

        return candidate_batches[best].detach().clone()

    def get_adaptive_xi(self) -> torch.Tensor:
        return self.last_xi

    def get_adaptive_diagnostics(self) -> dict:
        return {
            "xi": self.last_xi,
            "mean_similarity": self.last_mean_similarity,
            "mean_temporal_penalty": self.last_mean_temporal_penalty,
            "objective": self.last_objective,
            "candidate_xi": self.xi_candidates,
            "candidate_objectives": self.last_candidate_objectives,
            "candidate_similarities": self.last_candidate_similarities,
            "candidate_temporal_penalties": self.last_candidate_temporal_penalties,
            "pareto_mask": self.last_pareto_mask,
            "normalized_similarity_error": self.last_normalized_similarity_error,
            "normalized_temporal_error": self.last_normalized_temporal_error,
        }

    def fetch(self, plant_state: torch.Tensor, batch_size: int, valid_size: int) -> torch.Tensor:

        
        """Fetch a batch using the configured replay sampling strategy.

        Args:
            plant_state (torch.Tensor): Current state of the plant.
            batch_size (int): Number of samples to fetch.
            valid_size (int): Number of valid transitions currently stored.

        Returns:
            torch.Tensor: Gathered transition batch.
        """
        if valid_size <= 0:
            raise ValueError("Cannot fetch from an empty buffer.")
        if valid_size > self.replay_buf.size:
            raise ValueError(
                f"valid_size ({valid_size}) cannot exceed buffer_size ({self.replay_buf.size})."
            )

        if self.sampling_strategy == "truncated_geometric":
            indices = self.truncated_geometric_sampler.fetch(
                batch_size, valid_size
            )
            self._last_indices = indices.detach().clone()
            self.last_sampling_scores = None

            blend_count = max(1, min(self.blending_size, indices.numel()))
            self._last_blending_action = self.replay_buf.actions[
                indices[:blend_count]
            ].mean(dim=0)
            return self.replay_buf.gather(indices)

        t1 = time.time()
        # Get indices according to time order
        time_idx = torch.arange(1, self.replay_buf.size + 1, device=self.device)
        # print(f"time_idx: {time_idx}")
        
        # TODO: 10w * 10w -> 1w * 1w (generate vector)
        # self.upper_triangular_matrix = torch.ones(self.replay_buf.size, 
        #                                           self.replay_buf.size,
        #                                           device=self.device)
        self.upper_triangular_vector = torch.ones(self.replay_buf.size, 1, device=self.device)
        
        # obs = dual_buf.stu_buf.obs[:dual_buf.stu_buf.size]
        # actions = dual_buf.stu_buf.actions[:dual_buf.stu_buf.size]
        # rewards = dual_buf.stu_buf.rewards[:dual_buf.stu_buf.size]
        # print(f"obs: {obs}")
        # print(f"actions: {actions}")
        # print(f"rewards: {rewards}")
        
        # origin_obs = obs[:,:].square().sum(dim=1)
        # origin_actions = actions[:,:].square().sum(dim=1)
        # print(f"origin_obs: {origin_obs}")
        # print(f"origin_actions: {origin_actions}")
        
        obs = self.replay_buf.obs[:self.replay_buf.size]
        actions = self.replay_buf.actions[:self.replay_buf.size]
        rewards = self.replay_buf.rewards[:self.replay_buf.size]
        
        squeezed_obs = torch.sqrt(obs[:,:].square().sum(dim=1))
        squeezed_actions = torch.sqrt(actions[:,:].square().sum(dim=1))
        
        # print(f"--------------------- ACT-R Sampling Debug Info ---------------------")
        # print(f"squeezed_obs: {squeezed_obs}")
        # print(f"squeezed_actions: {squeezed_actions}")

        compacted_tuple = self.obs_weight * squeezed_obs + self.action_weight * squeezed_actions
        # print(f"compacted_item: {compacted_tuple}")
        # print(f"rewards.squeeze(): {rewards.squeeze()}")
        # print(f"compacted_item before reward weighting: {compacted_tuple}")
        
        # print(f"rewards before exp weighting: {rewards.squeeze()}")
        
        # Apply reward weighting
        rewards = torch.exp(rewards * 0.1)
        # rewards = torch.softmax(rewards.squeeze(), dim=0)
        
        compacted_tuple *= rewards.squeeze()
        # print(f"compacted_tuple: {compacted_tuple}", flush=True)
        # print(f"rewards after exp weighting: {rewards.squeeze()}")
        # print(f"compacted_item after reward weighting: {compacted_tuple}")
        
        family_ID = (compacted_tuple / self.family_criteria).floor()
        # print(f"family_ID: {family_ID}")
        
        
        for i in range(self.family_number):
            family_checking_i = i * torch.ones(self.replay_buf.size, device=self.device)
            # print(f"family_checking_i: {family_checking_i}")
            family_freezing_i = (family_ID == family_checking_i).to(torch.int)
            # print(f"family_freezing_i: {family_freezing_i}")
            # print(f"family_freezing_i dtype: {family_freezing_i.dtype}")
            # print(f"time_idx dtype: {time_idx.dtype}")
            # print(f"family_freezing_i shape: {family_freezing_i.shape}")
            elementwise_fr_score_i = (time_idx + 1).pow(self.memory_decay_factor) * family_freezing_i  # This is elementwise multiplications. Indx indicate time difference;
            # elementwise_fr_score_i = (time_idx + 1).pow(-10.0) * family_freezing_i  #
            # print(f"elementwise_fr_score_i: {elementwise_fr_score_i}")
            # sum_fr_score_i_origin = torch.matmul(self.upper_triangular_matrix, elementwise_fr_score_i)  # This is matrix-vector multiplication. 
            sum_fr_score_i = elementwise_fr_score_i.sum() * self.upper_triangular_vector.squeeze()  # ********** KEY FIX **********
            
            # print(f"sum_fr_score_i_origin: {sum_fr_score_i_origin}")
            # print(f"sum_fr_score_i before log: {sum_fr_score_i}")
            
            # Do the sum for the score:
            # sum_fr_score_i = torch.matmul(self.upper_triangular_matrix, elementwise_fr_score_i)  # This is matrix-vector multiplication. 

            
            # sum_fr_score_i = torch.log(sum_fr_score_i + 1e-8)
            
            sum_fr_score_i = torch.log(sum_fr_score_i + 1.0)
            
            
            fr_score_i = sum_fr_score_i * family_freezing_i  # This is elementwise multiplications.
            
            if i == 0:
                fr_score = fr_score_i
            else:
                fr_score = fr_score + fr_score_i
                
            # print(f"fr_score after family {i}: {fr_score}")

        # real_state = self.replay_buf.obs[self.replay_buf.size - 1]      # Assume last obs is the current state
        # real_state = torch.tensor([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0], device="cuda:0")
        sm_error = obs - plant_state    # Similarity error
        # print(f"obs: {obs}")
        # print(f"sm_error: {sm_error}")
        
        sm_score = (1.0 + torch.sqrt(sm_error[:,:].square().sum(dim=1))).pow(-1)  # Similarity score (the smaller the error, the higher the score)  
        
        # --------------------------------------------------
        # Critic loss score
         # --------------------------------------------------
        critic_score = self.critic_scores[:self.replay_buf.size]

        # normalize
        if critic_score.numel() > 1:
            critic_score = (
                critic_score - critic_score.min()
            ) / (
                critic_score.max() - critic_score.min() + 1e-8
            )

      
        valid_count = min(valid_size, sm_score.numel())

        if self.adaptive_xi:
            sm_score_active = sm_score[:valid_count]
            fr_score_active = fr_score[:valid_count]

            family_id_active = family_ID[:valid_count].long()
            elapsed_steps = torch.arange(
                1,
                valid_count + 1,
                dtype=torch.float32,
                device=self.device,
            )
            temporal_penalty = torch.zeros(
                valid_count,
                dtype=torch.float32,
                device=self.device,
            )

            lambda_fr = max(float(-self.memory_decay_factor), 1e-6)
            for cluster_id in range(self.family_number):
                cluster_mask = family_id_active == cluster_id
                cluster_size = int(cluster_mask.sum().item())
                if cluster_size == 0:
                    continue

                cluster_elapsed = elapsed_steps[cluster_mask].clamp_min(1.0)
                sum_decay = cluster_elapsed.pow(-lambda_fr).sum().clamp_min(1e-8)
                equivalent_age = (
                    torch.tensor(cluster_size, dtype=torch.float32, device=self.device)
                    / sum_decay
                ).pow(1.0 / lambda_fr)

                cluster_penalty = (
                    cluster_elapsed.max() / cluster_elapsed.min()
                ) * equivalent_age
                temporal_penalty[cluster_mask] = cluster_penalty

            topk_ids = self.select_adaptive_batch(
                similarity=sm_score_active,
                fr_activation=fr_score_active,
                temporal_penalty=temporal_penalty,
                batch_size=batch_size,
            )
            # Original fixed ranking (retained for experiment comparison):
            # cog_ranking = fr_score * self.fr_weight + sm_score * self.sm_weight
            # cog_ranking = fr_score_active + self.last_xi*sm_score_active
            cog_ranking = fr_score_active + 1.0*sm_score_active
            # Adaptive selection ranks by frequency/recency + xi * similarity.
            self.last_sampling_scores = (fr_score_active + self.last_xi * sm_score_active).detach()
        
            topk_values = cog_ranking[topk_ids]
        else:
            # cog_ranking = fr_score * self.fr_weight + sm_score * self.sm_weight
            cog_ranking = fr_score * 1.0 + sm_score * 1.0
            self.last_sampling_scores = cog_ranking[:valid_count].detach()
            topk_values, topk_ids = torch.topk(cog_ranking, batch_size)

        # Original PER-only ranking (retained for experiment comparison):
        # topk_values, topk_ids = torch.topk(critic_score, batch_size)

        # Save sampled replay-buffer indices for per
        self._last_indices = topk_ids.detach().clone()
        
        
        batch_samples = self.replay_buf.gather(topk_ids)
        
        # print(f"topk_values: {topk_values}")
        # print(f"topk_ids: {topk_ids}")

        blending_topk_ids = topk_ids[:self.blending_size]
        blending_topk_values = topk_values[:self.blending_size]  
        
        temperature = torch.tensor(0.5, device=self.device)
        blending_topk_values = torch.softmax(blending_topk_values / temperature, dim=-1)
        # print(f"topk_values after softmax: {blending_topk_values}")
        
        blending_action_pool = actions[blending_topk_ids]
        # print(f"actions: {actions}")
        # print(f"blending_action_pool: {blending_action_pool}")
        
        blending_action = torch.sum(blending_action_pool * blending_topk_values.unsqueeze(-1), dim=0)
        # print(f"blending_action: {blending_action}")
        
        self._last_blending_action = blending_action
        
        
        t2 = time.time()
        # print(f"Sampling time: {t2 - t1} seconds")
        # print(f"batch_samples: {batch_samples}")
        
        # print(f"replay_buf name: {self.replay_buf.buf_name}")
        
        return batch_samples

   
    def mix_per_probabilities(self, per_probs, cognitive_weight, eps=1e-6):
        """Combine PER probabilities with this sampler's latest cognitive scores."""
        if not 0.0 <= cognitive_weight <= 1.0:
            raise ValueError("cognitive_weight must be between 0 and 1")
        if cognitive_weight == 0.0:
            return per_probs
        scores = self.last_sampling_scores
        if scores is None or scores.numel() != per_probs.numel():
            raise ValueError("cognitive scores must match the valid replay size")
        scores = scores.detach().to(device=per_probs.device, dtype=per_probs.dtype).reshape(-1)
        if not torch.isfinite(scores).all():
            raise ValueError("cognitive scores must be finite")
        scores = (scores - scores.min()) / (scores.max() - scores.min()).clamp_min(eps)
        cognitive_probs = torch.softmax(scores, dim=0)
        # return (1.0 - cognitive_weight) * per_probs + cognitive_weight * cognitive_probs
        return per_probs
    # out for per
    # def update(self, indices: np.ndarray, **kwargs):
    #     """ Update sampling priorities based on provided criteria."""
    #     pass      
    
    def update(self, indices, critic_loss=None, **kwargs):
        """Update critic score for sampled experiences."""
        if critic_loss is None:
            return
        
        indices = torch.as_tensor(
            indices,
            dtype=torch.long,
            device=self.device
        )
        
        critic_loss = torch.as_tensor(
            critic_loss,
            dtype=torch.float32,
            device=self.device
            ).detach().reshape(-1)
        self.critic_scores[indices] = critic_loss

    def get_blending_action(self) -> torch.Tensor:
        """Get the last blended action computed during sampling.

        Returns:
            torch.Tensor: The last blended action.
        """
        return self._last_blending_action

