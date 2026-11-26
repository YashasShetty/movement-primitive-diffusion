"""ProDMP causal transformer with a separate path for a low-dimensional context (e.g. the tissue's log Young's modulus).

In ProDMPCausalTransformerInnerModel, every observation feature enters through one shared linear layer per time step,
so a single scalar such as log E is one input among many. Here the last ``context_size`` features of the state (the
encoder concatenates observations in config order, so the context key has to come last) are also embedded by their
own MLP. The context embedding is
    - added to the sigma token of the condition memory, and appended to the memory as its own token, and
    - added to every action token at the decoder input,
so every attention layer and every predicted step sees it directly. The context features stay in the state as well.
"""

import torch

from omegaconf import DictConfig
from typing import Dict, Optional

from movement_primitive_diffusion.models.prodmp_causal_transformer_inner_model import ProDMPCausalTransformerInnerModel


class ProDMPContextTransformerInnerModel(ProDMPCausalTransformerInnerModel):
    def __init__(
        self,
        action_size: int,
        state_size: int,
        sigma_embedding_config: DictConfig,
        prodmp_handler_config: DictConfig,
        t_pred: int,
        t_obs: int,
        context_size: int = 1,
        n_layers: int = 8,
        n_heads: int = 4,
        embedding_size: int = 256,
        dropout_probability_embedding: float = 0,
        dropout_probability_attention: float = 0.01,
        n_cond_layers: int = 0,
    ) -> None:
        if not 0 < context_size < state_size:
            raise ValueError(f"context_size ({context_size}) must be in (0, state_size = {state_size})")
        super().__init__(
            action_size=action_size,
            state_size=state_size,
            sigma_embedding_config=sigma_embedding_config,
            prodmp_handler_config=prodmp_handler_config,
            t_pred=t_pred,
            t_obs=t_obs,
            n_layers=n_layers,
            n_heads=n_heads,
            embedding_size=embedding_size,
            dropout_probability_embedding=dropout_probability_embedding,
            dropout_probability_attention=dropout_probability_attention,
            n_cond_layers=n_cond_layers,
        )
        self.context_size = context_size
        self.context_embedding = torch.nn.Sequential(
            torch.nn.Linear(context_size, embedding_size),
            torch.nn.Mish(),
            torch.nn.Linear(embedding_size, embedding_size),
        )
        # Position of the extra context token in the condition memory (an Embedding, so get_optim_groups puts it in
        # the no-decay group like the other position embeddings)
        self.context_position_embedding = torch.nn.Embedding(1, embedding_size)
        self.context_embedding.apply(self._init_weights)
        self.context_position_embedding.apply(self._init_weights)

    def forward(
        self,
        state: torch.Tensor,
        noised_action: torch.Tensor,
        sigma: torch.Tensor,
        extra_inputs: Optional[Dict[str, torch.Tensor]] = None,
    ):
        minibatch_size = noised_action.shape[0]

        # (B, context_size): the context of the latest observation
        context = state[:, -1, -self.context_size :]
        # (B, 1, embedding_size)
        context_embedding = self.context_embedding(context).unsqueeze(1)

        action_embedding = self.action_embedding(noised_action)
        sigma_embedding = self.sigma_embedding(sigma.view(minibatch_size, -1)).unsqueeze(1)

        # Condition memory: [sigma + context, states..., context]
        condition_embedding = self.condition_embedding(state)
        condition_embedding = torch.cat([sigma_embedding + context_embedding, condition_embedding], dim=1)
        x = self.drop(condition_embedding + self.condition_position_embedding)
        x = torch.cat([x, self.drop(context_embedding + self.context_position_embedding.weight.unsqueeze(0))], dim=1)
        memory = self.encoder(x)

        # Decoder: every action token also gets the context
        x = self.drop(action_embedding + self.position_embedding + context_embedding)
        x = self.decoder(tgt=x, memory=memory, tgt_mask=self.mask, memory_mask=self.memory_mask)

        x = self.ln_f(x[:, -1, :])
        params = self.head(x)
        self.latest_prodmp_parameters = params

        trajectory = self.prodmp_handler.decode(params, **extra_inputs)

        return trajectory
