"""Sequential (Markov) and confidence heads for the DSpark draft model."""

import torch
from torch import nn

__all__ = [
    "ConfidenceHead",
    "MarkovHead",
]


class MarkovHead(nn.Module):
    """Low-rank sequential logit bias ``B = W1 @ W2``.

    ``W1`` indexes the verifier vocabulary (the previous token id); ``W2`` projects
    to the draft vocabulary so the bias adds onto the DFlash logits.
    """

    def __init__(
        self,
        *,
        verifier_vocab_size: int,
        draft_vocab_size: int,
        markov_rank: int,
        hidden_size: int,
        head_type: str = "vanilla",
        gru_hidden: int = 1024,
        corr_rank: int = 256,
    ) -> None:
        super().__init__()
        if markov_rank <= 0:
            raise ValueError(f"markov_rank must be > 0, got {markov_rank}")
        if head_type not in ("vanilla", "gated", "rnn", "domino"):
            raise ValueError(f"Unsupported markov_head_type: {head_type!r}")
        self.head_type = head_type
        self.markov_rank = markov_rank
        self.markov_w1 = nn.Embedding(verifier_vocab_size, markov_rank)
        self.markov_w2 = nn.Linear(markov_rank, draft_vocab_size, bias=False)
        if head_type == "gated":
            self.gate_proj = nn.Linear(hidden_size + markov_rank, markov_rank)
        elif head_type == "rnn":
            # Joint [gate; candidate; output] projection over [state; prev_emb; hidden].
            self.joint_proj = nn.Linear(2 * markov_rank + hidden_size, 3 * markov_rank)
        elif head_type == "domino":
            # Domino-style (arXiv:2605.29707): a GRU summarizes the draft-token
            # embeddings into a prefix state, then a low-rank head applies a
            # logit-space residual correction. The GRU is written by hand
            # (Linear + sigmoid/tanh) instead of nn.GRU, because Ascend NPU does
            # not support the fused DynamicGRUV2 op under bfloat16.
            self.gru_hidden = gru_hidden
            self.gru_ih = nn.Linear(markov_rank, 3 * gru_hidden)
            self.gru_hh = nn.Linear(gru_hidden, 3 * gru_hidden)
            self.corr_w1 = nn.Linear(hidden_size + gru_hidden, corr_rank)
            self.corr_w2 = nn.Linear(corr_rank, draft_vocab_size, bias=False)

    def prev_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Look up W1 embeddings for the given previous-token ids."""
        return self.markov_w1(token_ids.long())

    def block_bias(
        self,
        *,
        prev_token_ids: torch.Tensor,  # [N, block_size]
        hidden_states: torch.Tensor,  # [N, block_size, hidden]
        prev_emb: torch.Tensor | None = None,  # [N, block_size, r]
    ) -> torch.Tensor:
        """Return the per-position logit bias, shape [N, block_size, draft_vocab]."""
        if prev_emb is None:
            prev_emb = self.prev_embeddings(prev_token_ids)
        prev_emb = prev_emb.to(self.markov_w2.weight.dtype)

        if self.head_type == "vanilla":
            return self.markov_w2(prev_emb)

        if self.head_type == "gated":
            hidden_states = hidden_states.to(prev_emb.dtype)
            gate = torch.sigmoid(
                self.gate_proj(torch.cat([hidden_states, prev_emb], dim=-1))
            )
            return self.markov_w2(gate * prev_emb)

        if self.head_type == "domino":
            # Domino-style (arXiv:2605.29707): GRU prefix state + low-rank
            # logit-space residual correction. Position k corrects with the
            # state S_{k-1} that precedes token k, matching the accepted-prefix
            # regime where earlier tokens have already been verified. The GRU is
            # unrolled by hand to stay on supported NPU ops (no DynamicGRUV2).
            hidden_states = hidden_states.to(prev_emb.dtype)
            num_blocks, block_size, _ = prev_emb.shape
            h = prev_emb.new_zeros(num_blocks, self.gru_hidden)
            gru_out = []
            for k in range(block_size):
                gi = self.gru_ih(prev_emb[:, k])  # [num_blocks, 3*gru_hidden]
                gh = self.gru_hh(h)  # [num_blocks, 3*gru_hidden]
                gi_r, gi_z, gi_n = gi.chunk(3, dim=-1)
                gh_r, gh_z, gh_n = gh.chunk(3, dim=-1)
                r = torch.sigmoid(gi_r + gh_r)
                z = torch.sigmoid(gi_z + gh_z)
                n = torch.tanh(gi_n + r * gh_n)
                h = (1.0 - z) * n + z * h
                gru_out.append(h)
            gru_out = torch.stack(gru_out, dim=1)  # [num_blocks, block_size, gru_hidden]
            shifted = torch.cat(
                [gru_out.new_zeros(num_blocks, 1, self.gru_hidden), gru_out[:, :-1, :]],
                dim=1,
            )
            cat = torch.cat([hidden_states, shifted], dim=-1)
            return self.corr_w2(torch.nn.functional.silu(self.corr_w1(cat)))

        # rnn: maintain a recurrent state across block positions.
        hidden_states = hidden_states.to(prev_emb.dtype)
        num_blocks, block_size, _ = prev_emb.shape
        state = prev_emb.new_zeros(num_blocks, self.markov_rank)
        outputs = []
        for k in range(block_size):
            z = torch.cat([state, prev_emb[:, k], hidden_states[:, k]], dim=-1)
            gate_raw, cand_raw, out_raw = self.joint_proj(z).chunk(3, dim=-1)
            gate = torch.sigmoid(gate_raw)
            state = gate * state + (1.0 - gate) * torch.tanh(cand_raw)
            outputs.append(self.markov_w2(torch.tanh(out_raw)))
        return torch.stack(outputs, dim=1)


class ConfidenceHead(nn.Module):
    """Per-position acceptance-probability predictor (linear -> scalar logit)."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.proj(features).squeeze(-1)
