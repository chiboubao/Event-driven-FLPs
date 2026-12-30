"""
Policy and value network of PPO. The observation of FLPEnv is read as a graph:

  one token per workstation   positions of P and D, savings of its 7 own actions, its total flows
  one vector per pair         distances, demands, shares of the cost, saving of the exchange of their sites

Attention layers mix the tokens. The scores of the 7 actions of a workstation come from its token, the score of an
exchange from the two tokens and their pair vector, always with the same weights. The number of parameters does
therefore not depend on the number of workstations.
"""
import numpy as np
import torch
import torch.nn as nn

NODE_FEATURES, PAIR_FEATURES, NODE_ACTIONS = 18, 8, 7


def _linear(n_in, n_out, gain=np.sqrt(2)):
    layer = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class AttentionBlock(nn.Module):
    """Self-attention between workstations. The pair vectors add a bias to the attention scores."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.Tanh(), nn.Linear(2 * d_model, d_model))

    def forward(self, h, bias):
        """h: (batch, N, d_model); bias: (batch, heads, N, N)."""
        batch, n, d_model = h.shape
        q, k, v = self.qkv(self.norm1(h)).reshape(batch, n, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        attention = (q @ k.transpose(-1, -2)) / self.d_head ** 0.5 + bias
        # the softmax is written out: on a processor, this is several times faster than torch.softmax for such small tensors
        attention = (attention - attention.max(-1, keepdim=True).values).exp()
        attention = attention / attention.sum(-1, keepdim=True)
        y = (attention @ v).transpose(1, 2).reshape(batch, n, d_model)
        h = h + self.proj(y)
        return h + self.mlp(self.norm2(h))


class PolicyValueNetwork(nn.Module):
    def __init__(self, n, d_model=64, n_layers=3, n_heads=4):
        super().__init__()
        self.n, self.n_layers, self.n_heads = n, n_layers, n_heads
        pairs = torch.triu_indices(n, n, 1)                    # pairs m < k, in the order of the exchange actions
        self.register_buffer('pair_i', pairs[0])
        self.register_buffer('pair_j', pairs[1])
        self.register_buffer('eye', torch.eye(n))
        self.lookahead_weight = nn.Parameter(torch.ones(1))
        self.node_in = _linear(NODE_FEATURES, d_model)
        self.edge_bias = nn.Linear(PAIR_FEATURES, n_layers * n_heads)
        self.blocks = nn.ModuleList([AttentionBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.node_head = _linear(d_model, NODE_ACTIONS, gain=0.01)
        self.swap_head = nn.Sequential(_linear(d_model + PAIR_FEATURES, d_model), nn.Tanh(), _linear(d_model, 1, gain=0.01))
        self.value_head = nn.Sequential(_linear(2 * d_model + 3, d_model), nn.Tanh(), _linear(d_model, 1, gain=1.0))

    def _encode(self, obs):
        """(tokens after attention, pair vectors, the 3 numbers cost / best cost / time)."""
        batch, n = obs.shape[0], self.n
        xy = obs[:, :4 * n].reshape(batch, n, 4)
        dist, demand, flow = obs[:, 4 * n:4 * n + 3 * n * n].reshape(batch, 3, n, n).unbind(1)
        start = 4 * n + 3 * n * n
        scalars = obs[:, start:start + 3]
        savings = (obs[:, start + 3:] / 5.0).clamp(-3.0, 3.0)                    # same scale as the other inputs
        own_savings = savings[:, :NODE_ACTIONS * n].reshape(batch, n, NODE_ACTIONS)
        swap_savings = obs.new_zeros(batch, n, n)
        swap_savings[:, self.pair_i, self.pair_j] = savings[:, NODE_ACTIONS * n:]
        swap_savings = swap_savings + swap_savings.transpose(1, 2)
        node = torch.cat((xy, own_savings,
                          demand.sum(2, keepdim=True), demand.sum(1).unsqueeze(-1),
                          flow.sum(2, keepdim=True), flow.sum(1).unsqueeze(-1),
                          scalars.unsqueeze(1).expand(batch, n, 3)), dim=-1)
        pair = torch.stack((dist, dist.transpose(1, 2), demand, demand.transpose(1, 2),
                            flow, flow.transpose(1, 2), swap_savings, self.eye.expand(batch, n, n)), dim=-1)
        h = torch.tanh(self.node_in(node))
        bias = self.edge_bias(pair).reshape(batch, n, n, self.n_layers, self.n_heads).permute(3, 0, 4, 1, 2)
        for layer, block in enumerate(self.blocks):
            h = block(h, bias[layer])
        return self.norm(h), pair, scalars

    def _policy(self, obs, mask, h, pair):
        own = self.node_head(h).reshape(obs.shape[0], -1)
        both = torch.cat((h[:, self.pair_i] + h[:, self.pair_j],
                          pair[:, self.pair_i, self.pair_j] + pair[:, self.pair_j, self.pair_i]), dim=-1)
        logits = torch.cat((own, self.swap_head(both).squeeze(-1)), dim=1)
        # the savings are added to the scores: the untrained policy already prefers the actions that save cost
        logits = logits + self.lookahead_weight * obs[..., -logits.shape[1]:]
        return torch.distributions.Categorical(logits=logits.masked_fill(~mask, -1e9))

    def _value(self, h, scalars):
        return self.value_head(torch.cat((h.mean(1), h.max(1).values, scalars), dim=-1)).squeeze(-1)

    def policy(self, obs, mask):
        h, pair, _ = self._encode(obs)
        return self._policy(obs, mask, h, pair)

    def value(self, obs):
        h, _, scalars = self._encode(obs)
        return self._value(h, scalars)

    def policy_and_value(self, obs, mask):
        h, pair, scalars = self._encode(obs)
        return self._policy(obs, mask, h, pair), self._value(h, scalars)
