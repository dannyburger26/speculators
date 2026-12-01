"""Expand a DSpark-style Markov tree pool from one backbone block."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any

import torch

from speculators.tree.pack import PackMode, pack_tree_nodes
from speculators.tree.types import PackedTree


@dataclass
class ExpandedPackedTree:
    """Packed draft tree plus the live expand parents used at each depth."""

    packed: PackedTree
    frontier_parents: list[list[int]]


def _draft_ids_to_target(draft: Any, draft_ids: torch.Tensor) -> torch.Tensor:
    if not getattr(draft, "use_draft_vocab", False) or getattr(draft, "d2t", None) is None:
        return draft_ids
    return (draft_ids + draft.d2t.to(draft_ids.device)).long()


def _frontier_step_logits(
    draft: Any,
    *,
    depth_logits: torch.Tensor,
    depth_hidden: torch.Tensor,
    frontier_target_tokens: torch.Tensor,
    frontier_states: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    markov_head = getattr(draft, "markov_head", None)
    width = int(frontier_target_tokens.numel())
    if markov_head is None:
        return depth_logits.unsqueeze(0).expand(width, -1), None

    step_hidden = depth_hidden.unsqueeze(0).expand(width, -1)
    if getattr(markov_head, "head_type", None) == "rnn":
        previous = markov_head.prev_embeddings(frontier_target_tokens.long())
        previous = previous.to(markov_head.markov_w2.weight.dtype)
        if frontier_states is None:
            frontier_states = previous.new_zeros(width, markov_head.markov_rank)
        else:
            frontier_states = frontier_states.to(previous.dtype)
        recurrent_input = torch.cat(
            [frontier_states, previous, step_hidden.to(previous.dtype)],
            dim=-1,
        )
        gate_raw, candidate_raw, output_raw = markov_head.joint_proj(
            recurrent_input
        ).chunk(3, dim=-1)
        gate = torch.sigmoid(gate_raw)
        new_states = gate * frontier_states + (1.0 - gate) * torch.tanh(candidate_raw)
        bias = markov_head.markov_w2(torch.tanh(output_raw))
        return depth_logits.unsqueeze(0) + bias, new_states

    bias = markov_head.block_bias(
        prev_token_ids=frontier_target_tokens.reshape(-1, 1),
        hidden_states=step_hidden.unsqueeze(1),
    )[:, 0, :]
    return depth_logits.unsqueeze(0) + bias, None


def expand_and_pack_tree(
    draft: Any,
    *,
    anchor_token_id: int,
    block_base_logits: torch.Tensor,
    block_hidden: torch.Tensor,
    first_draft_slot: int,
    max_proposal_tokens: int,
    top_k: int,
    max_nodes: int,
    pack_mode: PackMode = "leaf-up",
) -> ExpandedPackedTree:
    """Build candidate pool then pack. Proposal path is inference-style."""
    if int(top_k) < 2:
        raise ValueError("tree expansion requires top_k >= 2")
    device = block_base_logits.device
    first = int(first_draft_slot)
    stop = first + int(max_proposal_tokens)
    depth_logits = block_base_logits[first:stop, :]
    depth_hidden = block_hidden[first:stop, :]
    if depth_logits.shape[0] != int(max_proposal_tokens):
        raise RuntimeError(
            f"expected {max_proposal_tokens} draft depths, got {depth_logits.shape[0]}"
        )

    vocab_size = int(depth_logits.shape[-1])
    k = min(int(top_k), vocab_size)
    use_rnn = getattr(getattr(draft, "markov_head", None), "head_type", None) == "rnn"

    pool_tokens = torch.empty(0, dtype=torch.long, device=device)
    pool_scores = torch.empty(0, dtype=torch.float32, device=device)
    pool_parents = torch.empty(0, dtype=torch.long, device=device)
    pool_depths = torch.empty(0, dtype=torch.long, device=device)

    frontier_tokens = torch.tensor([anchor_token_id], dtype=torch.long, device=device)
    frontier_scores = torch.zeros(1, dtype=torch.float32, device=device)
    frontier_pool = torch.full((1,), -1, dtype=torch.long, device=device)
    frontier_states = None
    frontier_parents: list[list[int]] = []

    if use_rnn and first > 0:
        for reserved_slot in range(first):
            _, frontier_states = _frontier_step_logits(
                draft,
                depth_logits=block_base_logits[reserved_slot, :],
                depth_hidden=block_hidden[reserved_slot, :],
                frontier_target_tokens=frontier_tokens,
                frontier_states=frontier_states,
            )

    with torch.no_grad():
        for depth in range(int(max_proposal_tokens)):
            frontier_parents.append([int(x) for x in frontier_tokens.detach().tolist()])
            width = int(frontier_tokens.numel())
            corrected_logits, new_states = _frontier_step_logits(
                draft,
                depth_logits=depth_logits[depth],
                depth_hidden=depth_hidden[depth],
                frontier_target_tokens=frontier_tokens,
                frontier_states=frontier_states,
            )
            log_probs = torch.log_softmax(corrected_logits.float(), dim=-1)
            top_values, top_draft_ids = log_probs.topk(k, dim=-1)
            top_target_ids = _draft_ids_to_target(draft, top_draft_ids)
            candidate_scores = frontier_scores.unsqueeze(1) + top_values
            num_candidates = width * k
            pool_start = int(pool_tokens.numel())

            pool_parents = torch.cat(
                [pool_parents, frontier_pool.repeat_interleave(k)]
            )
            pool_tokens = torch.cat([pool_tokens, top_target_ids.reshape(-1)])
            pool_scores = torch.cat([pool_scores, candidate_scores.reshape(-1)])
            pool_depths = torch.cat(
                [
                    pool_depths,
                    torch.full(
                        (num_candidates,), depth, dtype=torch.long, device=device
                    ),
                ]
            )

            keep = min(k, num_candidates)
            selected = candidate_scores.reshape(-1).topk(keep).indices
            frontier_tokens = top_target_ids.reshape(-1)[selected]
            frontier_scores = candidate_scores.reshape(-1)[selected]
            frontier_pool = pool_start + selected
            if use_rnn and new_states is not None:
                frontier_states = new_states[selected // k]

    packed = pack_tree_nodes(
        pool_tokens=pool_tokens,
        pool_parents=pool_parents,
        pool_depths=pool_depths,
        pool_scores=pool_scores,
        max_nodes=max_nodes,
        top_k=top_k,
        mode=pack_mode,
    )
    return ExpandedPackedTree(packed=packed, frontier_parents=frontier_parents)


def _gather_full_weight(w: torch.Tensor, full_size: int) -> torch.Tensor:
    """Gather a dim-0 (vocab) sharded weight [V/tp, R] back to full [V, R].

    Replicated (already full) weights pass through unchanged. Assumes a plain
    vocab-parallel shard (the DSpark identity-map setting where verifier, draft
    and target vocabularies coincide at ``full_size``).
    """
    if full_size <= 0 or w.shape[0] == full_size:
        return w
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return w
    world = torch.distributed.get_world_size()
    if w.shape[0] * world != full_size:
        return w  # not a simple dim-0 shard; leave as-is (caller guards)
    chunks = [torch.empty_like(w) for _ in range(world)]
    torch.distributed.all_gather(chunks, w)
    return torch.cat(chunks, dim=0)


def _best_first_select(
    log_probs: torch.Tensor,  # [D, C, C] transfer log-prob (log_softmax over child)
    candidate_ids: torch.Tensor,  # [D, C] target-vocab candidates
    root_token_id: int,
    budget: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Global best-first over a fixed [D, C] candidate lattice (MegaTree).

    Mirrors the inference-side ``_build_tree_best_first_kernel``: the parent of
    a lattice candidate at depth ``d`` is the candidate at depth ``d-1``; the
    CxC Markov transition is pre-scored and log_softmaxed; a priority queue pops
    the globally best (parent, child) edge ``budget`` times, closing ancestors
    automatically. Returns compact tree tensors (parent ids use 0=root, node ids
    1..budget), matching ``PackedTree.parent_indices`` indexing directly.
    """
    D, C, _ = log_probs.shape
    width = min(C, max(32, 1 << (budget - 1).bit_length()))

    flat = log_probs.reshape(D * C, C)
    top_vals, top_slots = flat.topk(width, dim=-1)  # [D*C, width]
    top_vals = top_vals.view(D, C, width)
    top_slots = top_slots.view(D, C, width)

    tokens: list[int] = [int(root_token_id)]
    tree_depths: list[int] = [0]
    parents: list[int] = [-1]
    scores: list[float] = [0.0]

    # Each popped node (as a parent) keeps a cursor (d, p, w) into its sorted
    # children row. Node 0 is the root; its children are the depth-0 lattice.
    cursor: dict[int, tuple[int, int, int]] = {0: (0, 0, 0)}
    prefix: dict[int, float] = {0: 0.0}

    heap: list[tuple[float, int]] = []  # (-score, node_id)
    heapq.heappush(heap, (-(0.0 + float(top_vals[0, 0, 0])), 0))

    for node in range(1, budget + 1):
        neg, parent_node = heapq.heappop(heap)
        best = float(-neg)
        d, p, w = cursor[parent_node]
        pref = prefix[parent_node]
        slot = int(top_slots[d, p, w])

        tokens.append(int(candidate_ids[d, slot]))
        tree_depths.append(d + 1)
        parents.append(parent_node)
        scores.append(best)

        # Advance the parent to its next-best child.
        if w < width - 1:
            cursor[parent_node] = (d, p, w + 1)
            heapq.heappush(heap, (-(pref + float(top_vals[d, p, w + 1])), parent_node))

        # The popped child becomes a parent for the next lattice depth.
        if d + 1 < D:
            cursor[node] = (d + 1, slot, 0)
            prefix[node] = best
            heapq.heappush(heap, (-(best + float(top_vals[d + 1, slot, 0])), node))

    return (
        torch.tensor(tokens[1:], dtype=torch.long),
        torch.tensor(parents[1:], dtype=torch.long),
        torch.tensor(tree_depths[1:], dtype=torch.long),
        torch.tensor(scores[1:], dtype=torch.float32),
    )


def expand_and_pack_tree_best_first(
    draft: Any,
    *,
    anchor_token_id: int,
    block_base_logits: torch.Tensor,
    block_hidden: torch.Tensor,
    first_draft_slot: int,
    max_proposal_tokens: int,
    candidate_size: int,
    budget: int,
    pack_mode: PackMode = "leaf-up",
) -> PackedTree:
    """MegaTree best-first build: fixed top-C lattice + CxC Markov bilinear + best-first.

    Reproduces the inference-side DSpark MegaTree (``best_first.py`` +
    ``dspark_tree.py``) so the training tree is topologically identical to the
    decode tree. Only the vanilla Markov head is supported (best-first consumes
    the low-rank bilinear ``W1[parent] . W2[child]``). ``pack_mode`` is ignored:
    best-first already yields exactly ``budget`` prefix-closed nodes.
    """
    del pack_mode, block_hidden
    markov_head = getattr(draft, "markov_head", None)
    if markov_head is None or getattr(markov_head, "head_type", "vanilla") != "vanilla":
        raise RuntimeError("best_first requires a vanilla DSpark Markov head")

    device = block_base_logits.device
    first = int(first_draft_slot)
    D = int(max_proposal_tokens)
    depth_logits = block_base_logits[first : first + D]  # [D, V]
    if depth_logits.shape[0] != D:
        raise RuntimeError(f"expected {D} draft depths, got {depth_logits.shape[0]}")

    vocab = int(depth_logits.shape[-1])
    C = min(int(candidate_size), vocab)

    # Per-depth marginal top-C lattice, mapped to target vocabulary.
    unary, cand_draft_ids = depth_logits.topk(C, dim=-1)  # [D, C]
    candidate_ids = _draft_ids_to_target(draft, cand_draft_ids)  # [D, C]

    # CxC Markov transition W1[parent] . W2[child].
    w1 = _gather_full_weight(markov_head.markov_w1.weight, vocab).to(depth_logits.dtype)
    w2 = _gather_full_weight(markov_head.markov_w2.weight, vocab).to(depth_logits.dtype)
    parent_ids = torch.empty_like(candidate_ids)
    parent_ids[0] = int(anchor_token_id)
    parent_ids[1:] = candidate_ids[:-1]

    parent_emb = w1[parent_ids]  # [D, C, rank]
    child_emb = w2[candidate_ids]  # [D, C, rank]
    corrections = torch.bmm(parent_emb, child_emb.transpose(1, 2))  # [D, C, C]
    scores = corrections + unary.unsqueeze(2)  # [D, C, C]
    log_probs = torch.log_softmax(scores.float(), dim=-1)

    tokens, parents, depths, path_scores = _best_first_select(
        log_probs, candidate_ids, int(anchor_token_id), int(budget)
    )
    pool_indices = torch.arange(tokens.numel(), dtype=torch.long, device=device)
    return PackedTree(
        tokens=tokens.to(device),
        parent_indices=parents.to(device),
        depths=depths.to(device),
        path_scores=path_scores.to(device),
        pool_indices=pool_indices,
    )


def _target_to_draft_id(draft: Any, token_id: int, *, vocab_size: int) -> int | None:
    """Map a target token id onto the draft logit index, or None if missing."""
    tok = int(token_id)
    if getattr(draft, "use_draft_vocab", False) and getattr(draft, "t2d", None) is not None:
        t2d = draft.t2d
        if tok < 0 or tok >= int(t2d.numel()) or not bool(t2d[tok]):
            return None
        d2t = draft.d2t
        matches = (torch.arange(d2t.numel(), device=d2t.device) + d2t) == tok
        if not bool(matches.any()):
            return None
        return int(torch.arange(d2t.numel(), device=d2t.device)[matches][0].item())
    if tok < 0 or tok >= int(vocab_size):
        return None
    return tok


def _logits_for_prev(
    draft: Any,
    *,
    prev_token_id: int,
    depth_logits: torch.Tensor,
    depth_hidden: torch.Tensor,
) -> torch.Tensor:
    """Expansion logits at one parent token (same path as replay / vanilla Markov)."""
    markov_head = getattr(draft, "markov_head", None)
    if markov_head is None:
        return depth_logits
    prev = torch.tensor(
        [[int(prev_token_id)]], dtype=torch.long, device=depth_logits.device
    )
    bias = markov_head.block_bias(
        prev_token_ids=prev,
        hidden_states=depth_hidden.unsqueeze(0).unsqueeze(0),
    )[0, 0]
    return depth_logits + bias


def gold_enter_loss(
    draft: Any,
    *,
    gold_token_ids: list[int],
    anchor_token_id: int,
    block_base_logits: torch.Tensor,
    block_hidden: torch.Tensor,
    first_draft_slot: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Teacher-forced gold CE + rank vs the actual top-k at each gold parent.

    Discrete expand stays ``no_grad``; gradients only flow through gold logits.
    Rank is log(1 + sum_{j in top-k} exp(s_j - s_gold)).
    """
    zero = block_base_logits.sum() * 0.0
    metrics = {"gold_in_topk": 0.0, "gold_enter_depths": 0.0}
    if not gold_token_ids:
        return zero, zero, metrics

    vocab_size = int(block_base_logits.shape[-1])
    k = max(1, min(int(top_k), vocab_size))
    nlls: list[torch.Tensor] = []
    ranks: list[torch.Tensor] = []
    hits = 0
    prev = int(anchor_token_id)
    first = int(first_draft_slot)

    for depth, gold_tok in enumerate(gold_token_ids):
        slot = first + depth
        if slot >= int(block_base_logits.shape[0]):
            break
        logits = _logits_for_prev(
            draft,
            prev_token_id=prev,
            depth_logits=block_base_logits[slot],
            depth_hidden=block_hidden[slot],
        )
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        gold_id = _target_to_draft_id(draft, gold_tok, vocab_size=vocab_size)
        if gold_id is None:
            prev = int(gold_tok)
            continue
        s_gold = log_probs[gold_id]
        nlls.append(-s_gold)
        top_values, top_ids = log_probs.topk(k, dim=-1)
        delta = torch.cat(
            [s_gold.new_zeros(1), (top_values - s_gold).reshape(-1)],
            dim=0,
        )
        ranks.append(torch.logsumexp(delta, dim=0))
        if int(gold_id) in {int(x) for x in top_ids.detach().tolist()}:
            hits += 1
        prev = int(gold_tok)

    if not nlls:
        return zero, zero, metrics
    ce = torch.stack(nlls).mean()
    rank = torch.stack(ranks).mean()
    n = float(len(nlls))
    metrics["gold_in_topk"] = float(hits) / n
    metrics["gold_enter_depths"] = n
    return ce, rank, metrics


def live_coverage_loss(
    draft: Any,
    *,
    frontier_parents: list[list[int]],
    block_base_logits: torch.Tensor,
    block_hidden: torch.Tensor,
    block_target_logits: torch.Tensor,
    first_draft_slot: int,
    top_k: int,
    top_j: int | None = None,
    margin: float = 1.0,
    hinge_cap: float = 4.0,
    decay_gamma: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """TreeSpark coverage hinge on live expand parents (not gold parents).

    At parent ``u`` of depth ``d``, push target top-J tokens across the k-th
    draft logit. Discrete expand stays detached; logits are recomputed with grad.
    """
    zero = block_base_logits.sum() * 0.0
    metrics = {"coverage_parents": 0.0, "coverage_depths": 0.0}
    if not frontier_parents:
        return zero, metrics

    vocab_size = int(block_base_logits.shape[-1])
    k = max(1, min(int(top_k), vocab_size))
    j_count = max(1, min(int(top_j if top_j is not None else top_k), vocab_size))
    first = int(first_draft_slot)
    num = zero
    den = zero
    n_parents = 0
    n_depths = 0

    for depth, parents in enumerate(frontier_parents):
        if not parents:
            continue
        slot = first + depth
        if slot >= int(block_base_logits.shape[0]):
            break
        if slot >= int(block_target_logits.shape[0]):
            break
        target_probs = torch.softmax(block_target_logits[slot].float(), dim=-1)
        top_p, top_ids = target_probs.topk(j_count, dim=-1)
        mass = top_p.sum()
        eta = math.exp(-float(depth) / float(decay_gamma)) if decay_gamma > 0 else 1.0
        n_depths += 1
        for prev in parents:
            logits = _logits_for_prev(
                draft,
                prev_token_id=int(prev),
                depth_logits=block_base_logits[slot],
                depth_hidden=block_hidden[slot],
            ).float()
            boundary = logits.topk(k, dim=-1).values[-1]
            selected = logits[top_ids]
            hinge = (float(margin) - selected + boundary).clamp_min(0.0)
            if hinge_cap > 0:
                hinge = hinge.clamp_max(float(hinge_cap))
            num = num + float(eta) * (hinge * top_p).sum()
            den = den + float(eta) * mass
            n_parents += 1

    metrics["coverage_parents"] = float(n_parents)
    metrics["coverage_depths"] = float(n_depths)
    if n_parents == 0:
        return zero, metrics
    return num / (den + 1e-8), metrics


def replay_node_logprobs(
    draft: Any,
    *,
    tree_tokens: list[int],
    tree_parents: list[int],
    tree_depths: list[int],
    active_indices: list[int],
    anchor_token_id: int,
    block_base_logits: torch.Tensor,
    block_hidden: torch.Tensor,
    first_draft_slot: int,
) -> torch.Tensor:
    """Return logπ(token|parent) for ``active_indices`` with grad enabled."""
    if not active_indices:
        return block_base_logits.new_zeros(0)

    vocab_size = int(block_base_logits.shape[-1])
    logps: list[torch.Tensor] = []

    for node_i in active_indices:
        depth = int(tree_depths[node_i])
        slot = int(first_draft_slot) + depth
        parent = tree_parents[node_i]
        prev_tok = (
            int(anchor_token_id) if parent < 0 else int(tree_tokens[parent])
        )
        logits = _logits_for_prev(
            draft,
            prev_token_id=prev_tok,
            depth_logits=block_base_logits[slot],
            depth_hidden=block_hidden[slot],
        )
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        draft_id = _target_to_draft_id(
            draft, int(tree_tokens[node_i]), vocab_size=vocab_size
        )
        if draft_id is None:
            logps.append(log_probs.new_zeros(()))
            continue
        logps.append(log_probs[draft_id])

    return torch.stack(logps)
