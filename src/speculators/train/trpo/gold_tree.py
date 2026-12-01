"""Gold-tree PPO: A/B per depth, deep-first PG reward, clipped ρ + DSpark CE/TV."""

from __future__ import annotations

from typing import Any

import torch

from speculators.models.dspark.metrics import compute_metrics as dspark_compute_metrics
from speculators.models.metrics import LossConfig, resolve_loss_config
from speculators.train.trpo.expand import (
    _logits_for_prev,
    _target_to_draft_id,
    expand_and_pack_tree,
    expand_and_pack_tree_best_first,
)
from speculators.train.trpo.advantage import normalize_group
from speculators.train.trpo.reward import (
    compute_gto_tree_reward,
    packed_gold_prefix_len,
    train_tree_from_packed,
)
from speculators.train.trpo.slot import deep_slot_reward
from speculators.train.trpo.step import (
    _first_draft_slot,
    _gold_tokens_for_anchor,
    _proposal_tokens,
    _sample_from_anchor,
    finalize_trpo_metrics,
)
from speculators.tree.pack import PackMode

_DEFAULT_LOSS_CONFIG: LossConfig = resolve_loss_config('{"ce": 0.1, "tv": 0.9}')


def gold_tree_layer_loss(
    *,
    log_pi: torch.Tensor,  # [V]
    log_ref: torch.Tensor,  # [V], already detached
    gold_draft_id: int,
    tree_draft_ids: list[int],
    reward: float,
    clip_eps: float = 0.0,
) -> tuple[torch.Tensor, str]:
    """PPO A/B: L = -r * ρ, ρ = π / π_ref. ``clip_eps>0`` clamps ρ to [1-ε, 1+ε]."""
    rho = torch.exp(log_pi - log_ref)
    eps = float(clip_eps)
    if eps > 0.0:
        rho = torch.clamp(rho, 1.0 - eps, 1.0 + eps)
    r = float(reward)
    unique_ids: list[int] = []
    seen: set[int] = set()
    for tid in tree_draft_ids:
        if tid not in seen:
            unique_ids.append(tid)
            seen.add(tid)

    if gold_draft_id in seen:
        negs = [tid for tid in unique_ids if tid != gold_draft_id]
        loss = -r * rho[gold_draft_id]
        if negs:
            loss = loss + r * torch.stack([rho[tid] for tid in negs]).mean()
        return loss, "A"

    loss = -r * rho[gold_draft_id]
    if unique_ids:
        tree_t = torch.tensor(unique_ids, device=log_pi.device, dtype=torch.long)
        tmax = int(tree_t[log_pi[tree_t].argmax()].item())
        rest = [tid for tid in unique_ids if tid != tmax]
        loss = loss + r * rho[tmax]
        if rest:
            loss = loss + r * torch.stack([rho[tid] for tid in rest]).mean()
    return loss, "B"


def _apply_markov_to_blocks(
    draft: Any,
    logits: torch.Tensor,  # [1, A*B, V]
    hidden: torch.Tensor,  # [1, A*B, H]
    input_ids: torch.Tensor,
    anchored_block_indices: torch.Tensor,
    num_blocks: int,
) -> torch.Tensor:
    """Add DSpark Markov bias onto backbone logits (same as DSpark.forward)."""
    markov_head = getattr(draft, "markov_head", None)
    if markov_head is None:
        return logits
    block = int(draft.block_size)
    block_tokens = input_ids[0, anchored_block_indices].view(num_blocks, block)
    if getattr(draft.config, "sample_from_anchor", True):
        prev_token_ids = block_tokens
    else:
        prev_token_ids = torch.cat(
            [block_tokens[:, :1], block_tokens[:, :-1]], dim=1
        )
    hidden_blocks = hidden.view(num_blocks, block, -1)
    prev_emb = markov_head.prev_embeddings(prev_token_ids)
    markov_bias = markov_head.block_bias(
        prev_token_ids=prev_token_ids,
        hidden_states=hidden_blocks,
        prev_emb=prev_emb,
    )
    return (logits.view(num_blocks, block, -1) + markov_bias).view_as(logits)


def _backbone_with_seed(
    model: Any,
    *,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    verifier_last_hidden_states: torch.Tensor,
    document_ids: torch.Tensor,
    position_ids: torch.Tensor | None,
    max_anchors: int,
    anchor_seed: int,
):
    device = hidden_states.device
    cpu_state = torch.get_rng_state()
    npu_state = None
    if device.type == "npu" and hasattr(torch, "npu"):
        npu_state = torch.npu.get_rng_state()
    cuda_state = None
    if device.type == "cuda" and torch.cuda.is_available():
        cuda_state = torch.cuda.get_rng_state()
    try:
        torch.manual_seed(anchor_seed)
        if device.type == "npu" and hasattr(torch, "npu"):
            torch.npu.manual_seed_all(anchor_seed)
        elif device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(anchor_seed)
        return model._backbone_forward(  # noqa: SLF001
            hidden_states,
            input_ids,
            loss_mask,
            verifier_last_hidden_states,
            document_ids,
            position_ids,
            max_anchors=max_anchors,
        )
    finally:
        torch.set_rng_state(cpu_state)
        if npu_state is not None:
            torch.npu.set_rng_state(npu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state)


def compute_gold_tree_ppo_batch_loss(
    draft: Any,
    *,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    verifier_last_hidden_states: torch.Tensor,
    document_ids: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    max_anchors: int = 256,
    max_trpo_anchors: int = 32,
    tree_top_k: int = 4,
    tree_max_nodes: int = 16,
    tree_pack_mode: PackMode = "leaf-up",
    reward_gamma: float = 4.0,
    dspark_omega: float = 0.3,
    ppo_clip_eps: float = 0.5,
    loss_config: LossConfig | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Expand+pack like eval, clipped PPO on gold A/B (deep-first R_d), plus DSpark CE/TV."""
    del kwargs
    ref = getattr(draft, "_trpo_ref_model", None)
    if ref is None:
        raise RuntimeError("gold-tree PPO requires draft._trpo_ref_model")

    device = hidden_states.device
    anchor_seed = int(input_ids.detach().sum().item()) % (2**31 - 1)
    shared = dict(
        hidden_states=hidden_states,
        input_ids=input_ids,
        loss_mask=loss_mask,
        verifier_last_hidden_states=verifier_last_hidden_states,
        document_ids=document_ids,
        position_ids=position_ids,
        max_anchors=max_anchors,
        anchor_seed=anchor_seed,
    )
    hidden, base_logits, targets, aligned_loss_mask, anchored_block_indices = (
        _backbone_with_seed(draft, **shared)
    )
    with torch.no_grad():
        ref_hidden, ref_logits, _rt, _rm, ref_block_indices = _backbone_with_seed(
            ref, **shared
        )

    block = int(draft.block_size)
    num_blocks = int(base_logits.shape[1] // block)
    policy_logits = _apply_markov_to_blocks(
        draft, base_logits, hidden, input_ids, anchored_block_indices, num_blocks
    )
    dspark_loss, _dspark_metrics = dspark_compute_metrics(
        policy_logits,
        targets,
        None,
        aligned_loss_mask,
        block,
        loss_config=loss_config or _DEFAULT_LOSS_CONFIG,
        gamma=reward_gamma,
        confidence_head_alpha=0.0,
        sample_from_anchor=_sample_from_anchor(draft),
    )

    if not torch.equal(anchored_block_indices, ref_block_indices):
        zero = base_logits.sum() * 0.0
        loss = zero + float(dspark_omega) * dspark_loss
        return loss, finalize_trpo_metrics(
            {"trpo_loss": float(loss.detach().item()), "trpo_ce": float(dspark_loss.detach().item())}
        )

    base_blocks = base_logits.view(num_blocks, block, -1)
    hidden_blocks = hidden.view(num_blocks, block, -1)
    ref_base_blocks = ref_logits.view(num_blocks, block, -1)
    ref_hidden_blocks = ref_hidden.view(num_blocks, block, -1)
    mask_blocks = aligned_loss_mask.view(num_blocks, block)
    anchor_positions = anchored_block_indices.view(num_blocks, block)[:, 0]

    valid = mask_blocks.any(dim=-1)
    valid_idx = torch.nonzero(valid, as_tuple=False).view(-1)
    if valid_idx.numel() == 0:
        loss = base_logits.sum() * 0.0 + float(dspark_omega) * dspark_loss
        return loss, finalize_trpo_metrics(
            {"trpo_ce": float(dspark_loss.detach().item()), "trpo_loss": float(loss.detach().item())}
        )

    k = min(int(max_trpo_anchors), int(valid_idx.numel()))
    chosen = valid_idx[:k]
    first_slot = _first_draft_slot(draft)
    prop_len = _proposal_tokens(draft)
    sfa = _sample_from_anchor(draft)
    vocab_size = int(base_logits.shape[-1])

    tree_losses: list[torch.Tensor] = []
    n_a = 0.0
    n_b = 0.0
    n_layers = 0.0
    prefix_sum = 0.0
    gold_in_sum = 0.0
    reward_sum = 0.0

    for bi in chosen.tolist():
        anchor = int(anchor_positions[bi].item())
        gold = _gold_tokens_for_anchor(
            input_ids,
            anchor=anchor,
            proposal_tokens=prop_len,
            sample_from_anchor=sfa,
        )
        if len(gold) < 1:
            continue
        n_slots = min(len(gold), prop_len, max(0, block - first_slot))
        max_depth = n_slots - 1
        if max_depth < 0:
            continue
        expanded = expand_and_pack_tree(
            draft,
            anchor_token_id=int(input_ids[0, anchor].item()),
            block_base_logits=base_blocks[bi],
            block_hidden=hidden_blocks[bi],
            first_draft_slot=first_slot,
            max_proposal_tokens=min(prop_len, len(gold)),
            top_k=tree_top_k,
            max_nodes=tree_max_nodes,
            pack_mode=tree_pack_mode,
        )
        tree = train_tree_from_packed(expanded.packed, top_k=tree_top_k)
        prefix_sum += float(packed_gold_prefix_len(expanded.packed, gold))

        parent_idx = -1
        parent_token = int(input_ids[0, anchor].item())
        for depth, gold_tok in enumerate(gold):
            slot = first_slot + depth
            if slot >= block:
                break
            gold_id = _target_to_draft_id(draft, gold_tok, vocab_size=vocab_size)
            if gold_id is None:
                break
            child_idxs = [
                i
                for i, (p, dep) in enumerate(zip(tree.parents, tree.depths, strict=True))
                if p == parent_idx and dep == depth
            ]
            tree_draft_ids: list[int] = []
            for i in child_idxs:
                mapped = _target_to_draft_id(
                    draft, tree.tokens[i], vocab_size=vocab_size
                )
                if mapped is not None:
                    tree_draft_ids.append(mapped)

            log_pi = torch.log_softmax(
                _logits_for_prev(
                    draft,
                    prev_token_id=parent_token,
                    depth_logits=base_blocks[bi, slot],
                    depth_hidden=hidden_blocks[bi, slot],
                ).float(),
                dim=-1,
            )
            with torch.no_grad():
                log_ref = torch.log_softmax(
                    _logits_for_prev(
                        ref,
                        prev_token_id=parent_token,
                        depth_logits=ref_base_blocks[bi, slot],
                        depth_hidden=ref_hidden_blocks[bi, slot],
                    ).float(),
                    dim=-1,
                )
            reward = deep_slot_reward(depth, reward_gamma, max_depth)
            layer_loss, case = gold_tree_layer_loss(
                log_pi=log_pi,
                log_ref=log_ref.detach(),
                gold_draft_id=gold_id,
                tree_draft_ids=tree_draft_ids,
                reward=reward,
                clip_eps=ppo_clip_eps,
            )
            tree_losses.append(layer_loss)
            n_layers += 1.0
            reward_sum += float(reward)
            if case == "A":
                n_a += 1.0
                gold_in_sum += 1.0
                found = None
                for i in child_idxs:
                    if int(tree.tokens[i]) == int(gold_tok):
                        found = i
                        break
                if found is None:
                    break
                parent_idx = found
                parent_token = int(gold_tok)
            else:
                n_b += 1.0
                break

    if tree_losses:
        l_tree = torch.stack(tree_losses).mean()
    else:
        l_tree = base_logits.sum() * 0.0

    loss = l_tree + float(dspark_omega) * dspark_loss
    n_anc = float(k)
    metrics = finalize_trpo_metrics(
        {
            "trpo_anchors": n_anc,
            "trpo_nodes": n_layers / n_anc if n_anc else 0.0,
            "trpo_gold_nodes": prefix_sum / n_anc if n_anc else 0.0,
            "trpo_mean_reward_gold": reward_sum / n_layers if n_layers else 0.0,
            "trpo_pg": float(l_tree.detach().item()),
            "trpo_ce": float(dspark_loss.detach().item()),
            "trpo_cov": float(n_b / n_layers) if n_layers else 0.0,
            "trpo_rank": float(n_a / n_layers) if n_layers else 0.0,
            "trpo_gold_in_topk": float(gold_in_sum / n_layers) if n_layers else 0.0,
            "trpo_gold_prefix_packed": prefix_sum / n_anc if n_anc else 0.0,
            "trpo_loss": float(loss.detach().item()),
        }
    )
    loss = loss + 0.0 * base_logits.float().sum() * 0.0
    return loss, metrics


def _longest_accepted_path(packed: Any, gold: list[int]) -> list[int]:
    """Node indices of the longest root->leaf path matching ``gold`` prefix-wise."""
    tokens = packed.tokens.tolist()
    raw_parents = packed.parent_indices.tolist()
    parents = [(-1 if int(p) <= 0 else int(p) - 1) for p in raw_parents]
    depths = packed.depths.tolist()
    path: list[int] = []
    parent_idx = -1
    for d, gold_tok in enumerate(gold):
        found = None
        for i, (t, p, dep) in enumerate(zip(tokens, parents, depths, strict=True)):
            if p == parent_idx and int(t) == int(gold_tok) and int(dep) == d + 1:
                found = i
                break
        if found is None:
            break
        path.append(found)
        parent_idx = found
    return path


def _likelihood_ratio(
    draft: Any,
    ref: Any,
    packed: Any,
    path: list[int],
    base_block: torch.Tensor,
    hidden_block: torch.Tensor,
    ref_base_block: torch.Tensor,
    ref_hidden_block: torch.Tensor,
    first_slot: int,
    anchor_token_id: int,
) -> torch.Tensor:
    """GTO per-token likelihood ratio ``exp((log π(Ŝ) - log π_ref(Ŝ)) / l)``."""
    if not path:
        return base_block.new_tensor(1.0)
    vocab = int(base_block.shape[-1])
    log_pi = 0.0
    log_ref = 0.0
    for node_i in path:
        depth = int(packed.depths[node_i])
        slot = int(first_slot) + depth - 1
        p = int(packed.parent_indices[node_i])
        prev_tok = int(anchor_token_id) if p <= 0 else int(packed.tokens[p - 1])
        tok = int(packed.tokens[node_i])

        draft_id = _target_to_draft_id(draft, tok, vocab_size=vocab)
        if draft_id is None:
            return base_block.new_tensor(1.0)

        logits = _logits_for_prev(
            draft,
            prev_token_id=prev_tok,
            depth_logits=base_block[slot],
            depth_hidden=hidden_block[slot],
        ).float()
        lp = torch.log_softmax(logits, dim=-1)
        log_pi = log_pi + lp[draft_id]

        with torch.no_grad():
            rlogits = _logits_for_prev(
                ref,
                prev_token_id=prev_tok,
                depth_logits=ref_base_block[slot],
                depth_hidden=ref_hidden_block[slot],
            ).float()
            rlp = torch.log_softmax(rlogits, dim=-1)
            log_ref = log_ref + rlp[draft_id]

    return torch.exp((log_pi - log_ref) / float(len(path)))


def compute_gto_ppo_batch_loss(
    draft: Any,
    *,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    verifier_last_hidden_states: torch.Tensor,
    document_ids: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    max_anchors: int = 256,
    max_trpo_anchors: int = 32,
    tree_candidate_size: int = 256,
    tree_budget: int = 16,
    gto_eta: float = 1.0,
    gto_group_size: int = 4,
    ppo_clip_eps: float = 0.2,
    dspark_omega: float = 0.3,
    reward_gamma: float = 4.0,
    loss_config: LossConfig | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    """GTO (Group Tree Optimization) over MegaTree best-first trees.

    Replaces the per-depth gold A/B surrogate with a tree-level Draft Tree Reward:
    for each anchor the draft (and a frozen reference) builds a best-first tree,
    ``compute_gto_tree_reward`` scores the whole tree's expected acceptance length,
    the reward is debiased against the reference, standardized within a group of
    adjacent anchors, and a clipped likelihood-ratio surrogate is applied on the
    longest accepted sequence. See arXiv:2509.22134.
    """
    del kwargs
    ref = getattr(draft, "_trpo_ref_model", None)
    if ref is None:
        raise RuntimeError("GTO requires draft._trpo_ref_model")

    device = hidden_states.device
    anchor_seed = int(input_ids.detach().sum().item()) % (2**31 - 1)
    shared = dict(
        hidden_states=hidden_states,
        input_ids=input_ids,
        loss_mask=loss_mask,
        verifier_last_hidden_states=verifier_last_hidden_states,
        document_ids=document_ids,
        position_ids=position_ids,
        max_anchors=max_anchors,
        anchor_seed=anchor_seed,
    )
    hidden, base_logits, targets, aligned_loss_mask, anchored_block_indices = (
        _backbone_with_seed(draft, **shared)
    )
    with torch.no_grad():
        ref_hidden, ref_logits, _rt, _rm, ref_block_indices = _backbone_with_seed(
            ref, **shared
        )

    block = int(draft.block_size)
    num_blocks = int(base_logits.shape[1] // block)
    policy_logits = _apply_markov_to_blocks(
        draft, base_logits, hidden, input_ids, anchored_block_indices, num_blocks
    )
    dspark_loss, dspark_metrics = dspark_compute_metrics(
        policy_logits,
        targets,
        None,
        aligned_loss_mask,
        block,
        loss_config=loss_config or _DEFAULT_LOSS_CONFIG,
        gamma=reward_gamma,
        confidence_head_alpha=0.0,
        sample_from_anchor=_sample_from_anchor(draft),
    )

    if not torch.equal(anchored_block_indices, ref_block_indices):
        zero = base_logits.sum() * 0.0
        loss = zero + float(dspark_omega) * dspark_loss
        return loss, finalize_trpo_metrics(
            {
                "trpo_loss": float(loss.detach().item()),
                "trpo_ce": float(dspark_loss.detach().item()),
            }
        ), dspark_metrics

    base_blocks = base_logits.view(num_blocks, block, -1)
    hidden_blocks = hidden.view(num_blocks, block, -1)
    ref_base_blocks = ref_logits.view(num_blocks, block, -1)
    ref_hidden_blocks = ref_hidden.view(num_blocks, block, -1)
    target_blocks = targets.view(num_blocks, block, -1)
    mask_blocks = aligned_loss_mask.view(num_blocks, block)
    anchor_positions = anchored_block_indices.view(num_blocks, block)[:, 0]

    valid = mask_blocks.any(dim=-1)
    valid_idx = torch.nonzero(valid, as_tuple=False).view(-1)
    if valid_idx.numel() == 0:
        loss = base_logits.sum() * 0.0 + float(dspark_omega) * dspark_loss
        return loss, finalize_trpo_metrics(
            {"trpo_ce": float(dspark_loss.detach().item()), "trpo_loss": float(loss.detach().item())}
        ), dspark_metrics

    k = min(int(max_trpo_anchors), int(valid_idx.numel()))
    chosen = valid_idx[:k]
    first_slot = _first_draft_slot(draft)
    prop_len = _proposal_tokens(draft)
    sfa = _sample_from_anchor(draft)
    vocab_size = int(base_logits.shape[-1])

    debiased: list[float] = []
    ratios: list[torch.Tensor] = []
    n_anchors = 0
    reward_sum = 0.0
    prefix_sum = 0.0

    for bi in chosen.tolist():
        anchor = int(anchor_positions[bi].item())
        gold = _gold_tokens_for_anchor(
            input_ids,
            anchor=anchor,
            proposal_tokens=prop_len,
            sample_from_anchor=sfa,
        )
        if len(gold) < 1:
            continue
        anchor_tok = int(input_ids[0, anchor].item())
        max_depth = min(prop_len, len(gold))

        packed = expand_and_pack_tree_best_first(
            draft,
            anchor_token_id=anchor_tok,
            block_base_logits=base_blocks[bi],
            block_hidden=hidden_blocks[bi],
            first_draft_slot=first_slot,
            max_proposal_tokens=max_depth,
            candidate_size=tree_candidate_size,
            budget=tree_budget,
        )
        r_draft = compute_gto_tree_reward(
            packed,
            block_target_logits=target_blocks[bi],
            first_draft_slot=first_slot,
            eta=gto_eta,
        )
        with torch.no_grad():
            packed_ref = expand_and_pack_tree_best_first(
                ref,
                anchor_token_id=anchor_tok,
                block_base_logits=ref_base_blocks[bi],
                block_hidden=ref_hidden_blocks[bi],
                first_draft_slot=first_slot,
                max_proposal_tokens=max_depth,
                candidate_size=tree_candidate_size,
                budget=tree_budget,
            )
            r_ref = compute_gto_tree_reward(
                packed_ref,
                block_target_logits=target_blocks[bi],
                first_draft_slot=first_slot,
                eta=gto_eta,
            )

        debiased.append(r_draft - r_ref)
        reward_sum += r_draft
        path = _longest_accepted_path(packed, gold)
        prefix_sum += float(len(path))
        ratios.append(
            _likelihood_ratio(
                draft,
                ref,
                packed,
                path,
                base_blocks[bi],
                hidden_blocks[bi],
                ref_base_blocks[bi],
                ref_hidden_blocks[bi],
                first_slot,
                anchor_tok,
            )
        )
        n_anchors += 1

    if not ratios:
        loss = base_logits.sum() * 0.0 + float(dspark_omega) * dspark_loss
        return loss, finalize_trpo_metrics(
            {"trpo_ce": float(dspark_loss.detach().item()), "trpo_loss": float(loss.detach().item())}
        ), dspark_metrics

    advantages = normalize_group(debiased, eps=1e-6)
    gto_loss = base_logits.new_zeros(())
    for s, adv in zip(ratios, advantages, strict=True):
        s_clip = torch.clamp(s, 1.0 - ppo_clip_eps, 1.0 + ppo_clip_eps)
        gto_loss = gto_loss - torch.min(s * adv, s_clip * adv)
    gto_loss = gto_loss / len(ratios)

    loss = gto_loss + float(dspark_omega) * dspark_loss
    metrics = finalize_trpo_metrics(
        {
            "trpo_anchors": float(n_anchors),
            "trpo_nodes": float(tree_budget),
            "trpo_gold_nodes": prefix_sum / n_anchors if n_anchors else 0.0,
            "trpo_mean_reward_gold": reward_sum / n_anchors if n_anchors else 0.0,
            "trpo_pg": float(gto_loss.detach().item()),
            "trpo_ce": float(dspark_loss.detach().item()),
            "trpo_loss": float(loss.detach().item()),
        }
    )
    loss = loss + 0.0 * base_logits.float().sum() * 0.0
    return loss, metrics, dspark_metrics
