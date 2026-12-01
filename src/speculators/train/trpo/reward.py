"""Node rewards and gold-path merge for TRPO."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from speculators.tree.types import PackedTree


@dataclass
class TrainTree:
    """Packed draft tree plus optional gold nodes (training only)."""

    tokens: list[int]
    parents: list[int]  # -1 = anchor; else index into this list
    depths: list[int]
    path_scores: list[float]
    is_gold: list[bool]
    # For each depth, pool/top-k node indices in this list (draft only).
    depth_topk: dict[int, list[int]]


def _lists_from_packed(
    packed: PackedTree,
) -> tuple[list[int], list[int], list[int], list[float]]:
    tokens = [int(x) for x in packed.tokens.detach().cpu().tolist()]
    # packed parent_indices use 0=anchor, i+1=node i → convert to list index / -1
    raw_parents = [int(x) for x in packed.parent_indices.detach().cpu().tolist()]
    parents = [(-1 if p <= 0 else p - 1) for p in raw_parents]
    depths = [int(x) for x in packed.depths.detach().cpu().tolist()]
    scores = [float(x) for x in packed.path_scores.detach().cpu().tolist()]
    return tokens, parents, depths, scores


def _depth_topk(
    depths: list[int],
    scores: list[float],
    top_k: int,
) -> dict[int, list[int]]:
    by_depth: dict[int, list[int]] = {}
    for i, d in enumerate(depths):
        by_depth.setdefault(d, []).append(i)
    depth_topk: dict[int, list[int]] = {}
    for d, idxs in by_depth.items():
        idxs_sorted = sorted(idxs, key=lambda i: scores[i], reverse=True)
        depth_topk[d] = idxs_sorted[: max(1, int(top_k))]
    return depth_topk


def train_tree_from_packed(packed: PackedTree, *, top_k: int) -> TrainTree:
    """Packed draft tree only — no gold injection."""
    tokens, parents, depths, scores = _lists_from_packed(packed)
    return TrainTree(
        tokens=tokens,
        parents=parents,
        depths=depths,
        path_scores=scores,
        is_gold=[False] * len(tokens),
        depth_topk=_depth_topk(depths, scores, top_k),
    )


def packed_gold_prefix_len(packed: PackedTree, gold_token_ids: list[int]) -> int:
    """How many leading gold tokens are already in the packed tree (merge 前)."""
    tokens, parents, depths, _scores = _lists_from_packed(packed)
    parent_idx = -1
    matched = 0
    for depth, gold_tok in enumerate(gold_token_ids):
        found = None
        for i, (t, p, dg) in enumerate(zip(tokens, parents, depths, strict=True)):
            if p == parent_idx and t == int(gold_tok) and dg == depth:
                found = i
                break
        if found is None:
            break
        parent_idx = found
        matched += 1
    return matched


def merge_gold_path(
    packed: PackedTree,
    *,
    gold_token_ids: list[int],
    top_k: int,
) -> TrainTree:
    """Attach a gold chain after packing. Dedup same-parent same-token.

    Kept for tests / analysis. Training PG no longer uses the merged tree.
    """
    tree = train_tree_from_packed(packed, top_k=top_k)
    tokens = list(tree.tokens)
    parents = list(tree.parents)
    depths = list(tree.depths)
    scores = list(tree.path_scores)
    is_gold = list(tree.is_gold)

    parent_idx = -1
    for depth, gold_tok in enumerate(gold_token_ids):
        existing = None
        for i, (t, p, dg) in enumerate(zip(tokens, parents, depths, strict=True)):
            if p == parent_idx and t == int(gold_tok) and dg == depth:
                existing = i
                break
        if existing is None:
            tokens.append(int(gold_tok))
            parents.append(parent_idx)
            depths.append(depth)
            scores.append(0.0)
            is_gold.append(True)
            parent_idx = len(tokens) - 1
        else:
            is_gold[existing] = True
            parent_idx = existing

    return TrainTree(
        tokens=tokens,
        parents=parents,
        depths=depths,
        path_scores=scores,
        is_gold=is_gold,
        depth_topk=tree.depth_topk,
    )


def compute_node_rewards(
    tree: TrainTree,
    *,
    gold_token_ids: list[int],
) -> list[float]:
    """R(v) = max accept length through v, else 0 if prefix already mismatches."""
    n = len(tree.tokens)
    if n == 0:
        return []

    # Build children lists.
    children: list[list[int]] = [[] for _ in range(n)]
    roots: list[int] = []
    for i, p in enumerate(tree.parents):
        if p < 0:
            roots.append(i)
        else:
            children[p].append(i)

    # Prefix match length from root for each node (0 if unreachable / mismatch).
    prefix_ok = [False] * n
    accept_from_root = [0] * n  # matched tokens on path root→v inclusive if ok

    def _match_depth(node: int) -> int | None:
        """Return matched length along unique path if continuous match else None."""
        path: list[int] = []
        cur = node
        while cur >= 0:
            path.append(cur)
            cur = tree.parents[cur]
        path.reverse()
        matched = 0
        for depth, idx in enumerate(path):
            if depth >= len(gold_token_ids):
                return None
            if tree.tokens[idx] != int(gold_token_ids[depth]):
                return None
            matched = depth + 1
        return matched

    for i in range(n):
        m = _match_depth(i)
        if m is None:
            prefix_ok[i] = False
            accept_from_root[i] = 0
        else:
            prefix_ok[i] = True
            accept_from_root[i] = m

    # R(v) = max over leaves/ends in subtree of accept length, if v itself ok.
    # Equivalently: max accept_from_root over nodes in subtree that are ok
    # (including v). For a correct prefix node, deeper correct descendants
    # raise the max.
    rewards = [0.0] * n

    def _dfs(node: int) -> float:
        if not prefix_ok[node]:
            rewards[node] = 0.0
            for c in children[node]:
                _dfs(c)
            return 0.0
        best = float(accept_from_root[node])
        for c in children[node]:
            best = max(best, _dfs(c))
        rewards[node] = best
        return best

    for r in roots:
        _dfs(r)
    return rewards


def compute_gto_tree_reward(
    packed: PackedTree,
    *,
    block_target_logits: torch.Tensor,  # [block, V] verifier logits for this anchor block
    first_draft_slot: int,
    eta: float = 1.0,
) -> float:
    """GTO Draft Tree Reward: smooth-max over per-branch expected acceptance length.

    For each root->leaf path ``S = (x_1, ..., x_l)`` the expected accepted length
    is ``L = sum_j prod_{k<=j} T(x_k)``, where ``T(x_k)`` is the target model's
    probability of token ``x_k`` at its draft slot (the block-parallel marginal
    in DSpark). The tree reward is ``(1/eta) log sum_i exp(eta L_i)`` — a
    sampling-free differentiable surrogate of decode acceptance length (GTO,
    arXiv:2509.22134). ``eta`` interpolates max (eta->inf) and mean (eta->0).
    """
    n = int(packed.tokens.numel())
    if n == 0:
        return 0.0

    tokens = packed.tokens.detach().cpu().tolist()
    raw_parents = packed.parent_indices.detach().cpu().tolist()
    parents = [(-1 if int(p) <= 0 else int(p) - 1) for p in raw_parents]
    depths = packed.depths.detach().cpu().tolist()

    tgt_probs = torch.softmax(block_target_logits.float(), dim=-1).detach().cpu()
    n_slots = int(tgt_probs.shape[0])
    vocab = int(tgt_probs.shape[-1])

    tp: list[float] = []
    for i in range(n):
        slot = int(first_draft_slot) + int(depths[i]) - 1
        tok = int(tokens[i])
        if 0 <= slot < n_slots and 0 <= tok < vocab:
            tp.append(float(tgt_probs[slot, tok]))
        else:
            tp.append(0.0)

    children: list[list[int]] = [[] for _ in range(n)]
    for i, p in enumerate(parents):
        if p >= 0:
            children[p].append(i)
    leaves = [i for i in range(n) if not children[i]]

    branch_lengths: list[float] = []
    for leaf in leaves:
        path: list[int] = []
        cur = leaf
        while cur >= 0:
            path.append(cur)
            cur = parents[cur]
        path.reverse()
        cum = 1.0
        total = 0.0
        for idx in path:
            cum *= tp[idx]
            total += cum
        if total > 0.0:
            branch_lengths.append(total)

    if not branch_lengths:
        return 0.0
    L = torch.tensor(branch_lengths, dtype=torch.float32)
    return float((1.0 / eta) * torch.logsumexp(eta * L, dim=0).item())
