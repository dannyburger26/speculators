#!/usr/bin/env python3
"""Independent TRPO trainer entrypoint.

Reuses ``scripts/train.py`` setup (data, vLLM hidden states, DDP Trainer) but
replaces the draft ``forward`` with a TRPO objective. Existing CE/DSpark
training via ``scripts/train.py`` is unchanged.

Modes:
  * ``tree`` (default): expand + DeepTree pack + CE/coverage/PG
  * ``slot-ref``: no tree; slot top-k rewards with frozen reference draft
  * ``gold-tree``: eval-protocol tree, clipped PPO on gold A/B (deep-first R_d) + DSpark CE/TV
  * ``gto``: MegaTree best-first trees, GTO tree-level acceptance-length reward +
    debiased group-advantage + clipped likelihood-ratio (arXiv:2509.22134)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import torch

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import train as train_script  # noqa: E402

from speculators.train.trpo.gold_tree import (  # noqa: E402
    compute_gold_tree_ppo_batch_loss,
    compute_gto_ppo_batch_loss,
)
from speculators.train.trpo.step import (  # noqa: E402
    TRPO_METRIC_KEYS,
    compute_slot_ref_batch_loss,
    compute_trpo_batch_loss,
)

logger = logging.getLogger("speculators")


def _parse_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument(
        "--trpo-mode",
        type=str,
        default="tree",
        choices=["tree", "slot-ref", "gold-tree", "gto"],
        help="tree: expand/pack TRPO; slot-ref: slot top-k; gold-tree: A/B PPO; gto: MegaTree GTO.",
    )
    pre.add_argument("--tree-top-k", type=int, default=4)
    pre.add_argument("--tree-max-nodes", type=int, default=32)
    pre.add_argument(
        "--tree-candidate-size",
        type=int,
        default=256,
        help="GTO/MegaTree: per-depth marginal top-C candidate lattice size.",
    )
    pre.add_argument(
        "--gto-eta",
        type=float,
        default=1.0,
        help="GTO Draft Tree Reward smooth-max temperature (inf->max, 0->mean).",
    )
    pre.add_argument(
        "--gto-group-size",
        type=int,
        default=4,
        help="GTO group size for adjacent-anchor advantage standardization.",
    )
    pre.add_argument(
        "--tree-pack-mode",
        type=str,
        default="leaf-up",
        choices=["leaf-up", "score"],
    )
    pre.add_argument("--lambda-ce", type=float, default=1.0)
    pre.add_argument("--lambda-pg", type=float, default=0.1)
    pre.add_argument("--lambda-cov", type=float, default=0.1)
    pre.add_argument(
        "--lambda-rank",
        type=float,
        default=0.0,
        help="Unused gold-parent rank; kept for CLI compatibility (default 0).",
    )
    pre.add_argument(
        "--kl-coef",
        type=float,
        default=0.1,
        help="KL(π || π_ref) coefficient for slot-ref mode.",
    )
    pre.add_argument(
        "--ref-model-path",
        type=str,
        default="",
        help="Frozen reference draft path for slot-ref (default: --from-pretrained).",
    )
    pre.add_argument("--max-trpo-anchors", type=int, default=8)
    pre.add_argument(
        "--dspark-omega",
        type=float,
        default=0.3,
        help="Weight on DSpark CE/TV in gold-tree mode (L = L_tree + ω L_dspark).",
    )
    pre.add_argument(
        "--ppo-clip-eps",
        type=float,
        default=0.5,
        help="Gold-tree PPO: clamp ρ=π/π_ref to [1-ε, 1+ε]. 0 disables clip.",
    )
    pre.add_argument(
        "--checkpoint-every-steps",
        type=int,
        default=0,
        help="If >0, save a checkpoint every N optimizer steps (e.g. 500).",
    )
    pre.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="If >0, stop Trainer after this many optimizer steps (smoke trials).",
    )
    known, remaining = pre.parse_known_args()

    # Default backbone to dspark when user did not pass --speculator-type.
    argv0 = sys.argv[0]
    if "--speculator-type" not in remaining:
        remaining = ["--speculator-type", "dspark", *remaining]

    saved = sys.argv
    sys.argv = [argv0, *remaining]
    try:
        args = train_script.parse_args()
    finally:
        sys.argv = saved

    for key, value in vars(known).items():
        setattr(args, key, value)
    return args


# gto 模式上报的 trpo 字段（去掉恒为 0、无意义的 cov/rank/gold_in_topk/gold_prefix_packed）
GTO_TRPO_KEYS: tuple[str, ...] = (
    "trpo_anchors",
    "trpo_nodes",
    "trpo_gold_nodes",
    "trpo_mean_reward_gold",
    "trpo_pg",
    "trpo_ce",
    "trpo_loss",
)


def _metric_bundle(
    loss: torch.Tensor,
    metrics: dict[str, float],
    keys: tuple[str, ...] = TRPO_METRIC_KEYS,
) -> dict[str, torch.Tensor]:
    counted = {}
    device = loss.device
    for key in keys:
        counted[f"{key}_sum"] = torch.tensor(
            float(metrics.get(key, 0.0)), device=device
        )
        counted[f"{key}_total"] = torch.ones((), device=device)
    counted["loss_sum"] = torch.tensor(
        float(metrics.get("trpo_loss", 0.0)), device=device
    )
    counted["loss_total"] = torch.ones((), device=device)
    return counted


def _install_tree_forward(draft: torch.nn.Module, trpo_cfg: dict[str, Any]) -> None:
    def forward(  # noqa: ANN001
        self,
        hidden_states,
        input_ids,
        loss_mask,
        verifier_last_hidden_states,
        document_ids,
        position_ids=None,
        **kwargs,
    ):
        for key in (
            "loss_config",
            "gamma",
            "confidence_head_alpha",
            "per_position_loss_weight",
            "dpace_alpha",
            "max_anchors",
        ):
            kwargs.pop(key, None)

        loss, metrics = compute_trpo_batch_loss(
            self,
            hidden_states=hidden_states,
            input_ids=input_ids,
            loss_mask=loss_mask,
            verifier_last_hidden_states=verifier_last_hidden_states,
            document_ids=document_ids,
            position_ids=position_ids,
            max_anchors=trpo_cfg["max_anchors"],
            max_trpo_anchors=trpo_cfg["max_trpo_anchors"],
            tree_top_k=trpo_cfg["tree_top_k"],
            tree_max_nodes=trpo_cfg["tree_max_nodes"],
            tree_pack_mode=trpo_cfg["tree_pack_mode"],
            lambda_ce=trpo_cfg["lambda_ce"],
            lambda_pg=trpo_cfg["lambda_pg"],
            lambda_cov=trpo_cfg["lambda_cov"],
            lambda_rank=trpo_cfg["lambda_rank"],
            reward_gamma=trpo_cfg["reward_gamma"],
        )
        return None, loss, _metric_bundle(loss, metrics)

    draft.forward = forward.__get__(draft, draft.__class__)  # type: ignore[method-assign]
    logger.info(
        "Installed tree TRPO forward (pack=%s top_k=%s max_nodes=%s "
        "max_trpo_anchors=%s lambda_ce=%s lambda_pg=%s lambda_cov=%s)",
        trpo_cfg["tree_pack_mode"],
        trpo_cfg["tree_top_k"],
        trpo_cfg["tree_max_nodes"],
        trpo_cfg["max_trpo_anchors"],
        trpo_cfg["lambda_ce"],
        trpo_cfg["lambda_pg"],
        trpo_cfg["lambda_cov"],
    )


def _install_slot_ref_forward(draft: torch.nn.Module, trpo_cfg: dict[str, Any]) -> None:
    def forward(  # noqa: ANN001
        self,
        hidden_states,
        input_ids,
        loss_mask,
        verifier_last_hidden_states,
        document_ids,
        position_ids=None,
        **kwargs,
    ):
        for key in (
            "loss_config",
            "gamma",
            "confidence_head_alpha",
            "per_position_loss_weight",
            "dpace_alpha",
            "max_anchors",
        ):
            kwargs.pop(key, None)

        ref = getattr(self, "_trpo_ref_model", None)
        if ref is not None:
            # Keep reference on the same device as the batch (not under DDP).
            ref_param = next(ref.parameters(), None)
            if ref_param is not None and ref_param.device != hidden_states.device:
                ref.to(hidden_states.device)
            ref.eval()

        loss, metrics = compute_slot_ref_batch_loss(
            self,
            hidden_states=hidden_states,
            input_ids=input_ids,
            loss_mask=loss_mask,
            verifier_last_hidden_states=verifier_last_hidden_states,
            document_ids=document_ids,
            position_ids=position_ids,
            max_anchors=trpo_cfg["max_anchors"],
            max_trpo_anchors=trpo_cfg["max_trpo_anchors"],
            tree_top_k=trpo_cfg["tree_top_k"],
            reward_gamma=trpo_cfg["reward_gamma"],
            kl_coef=trpo_cfg["kl_coef"],
        )
        return None, loss, _metric_bundle(loss, metrics)

    draft.forward = forward.__get__(draft, draft.__class__)  # type: ignore[method-assign]
    logger.info(
        "Installed slot-ref TRPO forward (top_k=%s max_trpo_anchors=%s "
        "kl_coef=%s reward_gamma=%s)",
        trpo_cfg["tree_top_k"],
        trpo_cfg["max_trpo_anchors"],
        trpo_cfg["kl_coef"],
        trpo_cfg["reward_gamma"],
    )


def _install_gold_tree_forward(draft: torch.nn.Module, trpo_cfg: dict[str, Any]) -> None:
    def forward(  # noqa: ANN001
        self,
        hidden_states,
        input_ids,
        loss_mask,
        verifier_last_hidden_states,
        document_ids,
        position_ids=None,
        **kwargs,
    ):
        loss_config = kwargs.pop("loss_config", trpo_cfg.get("loss_config"))
        for key in (
            "gamma",
            "confidence_head_alpha",
            "per_position_loss_weight",
            "dpace_alpha",
            "max_anchors",
        ):
            kwargs.pop(key, None)
        ref = getattr(self, "_trpo_ref_model", None)
        if ref is not None:
            ref_param = next(ref.parameters(), None)
            if ref_param is not None and ref_param.device != hidden_states.device:
                ref.to(hidden_states.device)
            ref.eval()
        loss, metrics = compute_gold_tree_ppo_batch_loss(
            self,
            hidden_states=hidden_states,
            input_ids=input_ids,
            loss_mask=loss_mask,
            verifier_last_hidden_states=verifier_last_hidden_states,
            document_ids=document_ids,
            position_ids=position_ids,
            max_anchors=trpo_cfg["max_anchors"],
            max_trpo_anchors=trpo_cfg["max_trpo_anchors"],
            tree_top_k=trpo_cfg["tree_top_k"],
            tree_max_nodes=trpo_cfg["tree_max_nodes"],
            tree_pack_mode=trpo_cfg["tree_pack_mode"],
            reward_gamma=trpo_cfg["reward_gamma"],
            dspark_omega=trpo_cfg["dspark_omega"],
            ppo_clip_eps=trpo_cfg["ppo_clip_eps"],
            loss_config=loss_config,
        )
        return None, loss, _metric_bundle(loss, metrics)

    draft.forward = forward.__get__(draft, draft.__class__)  # type: ignore[method-assign]
    logger.info(
        "Installed gold-tree PPO forward (top_k=%s max_nodes=%s "
        "max_trpo_anchors=%s omega=%s clip_eps=%s deep_reward=True)",
        trpo_cfg["tree_top_k"],
        trpo_cfg["tree_max_nodes"],
        trpo_cfg["max_trpo_anchors"],
        trpo_cfg["dspark_omega"],
        trpo_cfg["ppo_clip_eps"],
    )


def _install_gto_forward(draft: torch.nn.Module, trpo_cfg: dict[str, Any]) -> None:
    def forward(  # noqa: ANN001
        self,
        hidden_states,
        input_ids,
        loss_mask,
        verifier_last_hidden_states,
        document_ids,
        position_ids=None,
        **kwargs,
    ):
        loss_config = kwargs.pop("loss_config", trpo_cfg.get("loss_config"))
        for key in (
            "gamma",
            "confidence_head_alpha",
            "per_position_loss_weight",
            "dpace_alpha",
            "max_anchors",
        ):
            kwargs.pop(key, None)
        ref = getattr(self, "_trpo_ref_model", None)
        if ref is not None:
            ref_param = next(ref.parameters(), None)
            if ref_param is not None and ref_param.device != hidden_states.device:
                ref.to(hidden_states.device)
            ref.eval()
        loss, metrics, dspark_metrics = compute_gto_ppo_batch_loss(
            self,
            hidden_states=hidden_states,
            input_ids=input_ids,
            loss_mask=loss_mask,
            verifier_last_hidden_states=verifier_last_hidden_states,
            document_ids=document_ids,
            position_ids=position_ids,
            max_anchors=trpo_cfg["max_anchors"],
            max_trpo_anchors=trpo_cfg["max_trpo_anchors"],
            tree_candidate_size=trpo_cfg["tree_candidate_size"],
            tree_budget=trpo_cfg["tree_max_nodes"],
            gto_eta=trpo_cfg["gto_eta"],
            gto_group_size=trpo_cfg["gto_group_size"],
            ppo_clip_eps=trpo_cfg["ppo_clip_eps"],
            dspark_omega=trpo_cfg["dspark_omega"],
            reward_gamma=trpo_cfg["reward_gamma"],
            loss_config=loss_config,
        )
        counted = _metric_bundle(loss, metrics, keys=GTO_TRPO_KEYS)
        # 合并 dspark 的 token 级 metric（accept_len/accept_rate/full_acc/position_*_acc）
        # 排除 loss_sum/loss_total，保留 trpo 的 loss（总 loss）
        for k, v in dspark_metrics.items():
            if k in ("loss_sum", "loss_total"):
                continue
            counted[k] = v.detach() if isinstance(v, torch.Tensor) else v
        return None, loss, counted

    draft.forward = forward.__get__(draft, draft.__class__)  # type: ignore[method-assign]
    logger.info(
        "Installed GTO forward (candidate=%s budget=%s eta=%s group=%s "
        "omega=%s clip_eps=%s)",
        trpo_cfg["tree_candidate_size"],
        trpo_cfg["tree_max_nodes"],
        trpo_cfg["gto_eta"],
        trpo_cfg["gto_group_size"],
        trpo_cfg["dspark_omega"],
        trpo_cfg["ppo_clip_eps"],
    )


def _freeze_ref(model: torch.nn.Module) -> torch.nn.Module:
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _patch_build_and_trainer(args: argparse.Namespace) -> None:
    mode = str(getattr(args, "trpo_mode", "tree"))
    trpo_cfg = {
        "max_anchors": int(args.max_anchors),
        "max_trpo_anchors": int(args.max_trpo_anchors),
        "tree_top_k": int(args.tree_top_k),
        "tree_max_nodes": int(args.tree_max_nodes),
        "tree_pack_mode": str(args.tree_pack_mode),
        "lambda_ce": float(args.lambda_ce),
        "lambda_pg": float(args.lambda_pg),
        "lambda_cov": float(args.lambda_cov),
        "lambda_rank": float(args.lambda_rank),
        "reward_gamma": float(getattr(args, "dflash_decay_gamma", 4.0)),
        "kl_coef": float(getattr(args, "kl_coef", 0.1)),
        "dspark_omega": float(getattr(args, "dspark_omega", 0.3)),
        "ppo_clip_eps": float(getattr(args, "ppo_clip_eps", 0.5)),
        "tree_candidate_size": int(getattr(args, "tree_candidate_size", 256)),
        "gto_eta": float(getattr(args, "gto_eta", 1.0)),
        "gto_group_size": int(getattr(args, "gto_group_size", 4)),
        "mode": mode,
    }
    max_steps = int(getattr(args, "max_steps", 0) or 0)
    ckpt_every = int(getattr(args, "checkpoint_every_steps", 0) or 0)
    ref_path = str(getattr(args, "ref_model_path", "") or "").strip()
    if not ref_path:
        ref_path = str(getattr(args, "from_pretrained", "") or "").strip()

    orig_build = train_script.build_draft_model

    def build_draft_model(*a, **kw):  # noqa: ANN001
        model = orig_build(*a, **kw)
        if mode in ("slot-ref", "gold-tree", "gto"):
            if not ref_path:
                raise ValueError(
                    f"{mode} mode needs --ref-model-path or --from-pretrained"
                )
            saved_from = args.from_pretrained
            args.from_pretrained = ref_path
            try:
                ref = orig_build(*a, **kw)
            finally:
                args.from_pretrained = saved_from
            object.__setattr__(model, "_trpo_ref_model", _freeze_ref(ref))
            if mode == "slot-ref":
                _install_slot_ref_forward(model, trpo_cfg)
            elif mode == "gto":
                _install_gto_forward(model, trpo_cfg)
            else:
                _install_gold_tree_forward(model, trpo_cfg)
            logger.info("Attached frozen reference draft from %s", ref_path)
        else:
            _install_tree_forward(model, trpo_cfg)
        return model

    train_script.build_draft_model = build_draft_model  # type: ignore[assignment]

    # Confidence head / unused params under DDP.
    from torch.nn.parallel import DistributedDataParallel as _DDP
    from speculators.train import trainer as trainer_mod

    _orig_ddp = _DDP

    def _ddp_unused_ok(module, *a, **kw):  # noqa: ANN001
        kw.setdefault("find_unused_parameters", True)
        return _orig_ddp(module, *a, **kw)

    trainer_mod.DistributedDataParallel = _ddp_unused_ok  # type: ignore[misc,assignment]

    if ckpt_every > 0:
        orig_sched = trainer_mod.Trainer._schedulers_step

        def _schedulers_step_and_ckpt(self):  # noqa: ANN001
            orig_sched(self)
            # ``global_step`` is incremented after ``_schedulers_step``.
            completed = int(self.global_step) + 1
            if completed % ckpt_every != 0:
                return
            logger.info("Saving step checkpoint step%s", completed)
            _save_periodic_checkpoint(self, completed)

        trainer_mod.Trainer._schedulers_step = _schedulers_step_and_ckpt  # type: ignore[assignment]
        logger.info("Will save weights every %s optimizer steps", ckpt_every)

    if max_steps > 0:
        orig_run = trainer_mod.Trainer.run_training

        def run_training(self):  # noqa: ANN001
            self._trpo_max_steps = max_steps
            self._trpo_steps_done = 0
            return _run_training_max_steps(self, orig_run)

        trainer_mod.Trainer.run_training = run_training  # type: ignore[assignment]


def _save_periodic_checkpoint(trainer, completed_step: int) -> None:
    """Save a mid-epoch checkpoint. Must be invoked on every rank.

    ``SingleGPUCheckpointer.save_checkpoint`` and ``save_scheduler_state_dict``
    are both ``@_rank0_only``: rank 0 writes, then **every** rank hits the
    decorator's ``dist.barrier()``. The step-500 crash wrapped those calls in
    ``if rank == 0`` and added a second barrier, so the two ranks waited on
    different collectives until HCCL timed out.

    Route through ``Trainer.maybe_save_checkpoint`` (same path as the official
    mid-epoch saver) so the directory is the integer epoch, ``training_state.json``
    is written, and resume can skip back to this step.
    """
    epoch = int(getattr(trainer, "current_epoch", 0) or 0)
    old_gs = trainer.global_step
    trainer.global_step = completed_step
    try:
        trainer.maybe_save_checkpoint(epoch, local_step=completed_step)
    finally:
        trainer.global_step = old_gs


def _run_training_max_steps(trainer, orig_run):  # noqa: ANN001
    """Run a truncated training loop when --max-steps is set."""
    from speculators.train.distributed import get_rank

    max_steps = int(getattr(trainer, "_trpo_max_steps", 0) or 0)
    if max_steps <= 0:
        return orig_run(trainer)

    logger.info("TRPO smoke mode: stopping after %s optimizer steps", max_steps)

    trainer.model.train()
    steps = 0
    device = next(trainer.model.parameters()).device
    for batch in trainer.train_loader:
        gpu_batch = {
            k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }
        for opt in trainer.optimizers:
            opt.zero_grad(set_to_none=True)
        _tok, loss, metrics = trainer.model(
            **gpu_batch, **trainer.config.train_call_kwargs
        )
        loss.backward()
        for opt in trainer.optimizers:
            opt.step()
        for scheduler in getattr(trainer, "schedulers", []) or []:
            scheduler.step()
        steps += 1
        if get_rank() == 0 and steps % max(1, trainer.config.log_freq) == 0:
            logger.info(
                "trpo_step=%s loss=%s metrics=%s",
                steps,
                float(loss.detach().item()),
                {k: metrics[k] for k in list(metrics)[:8]},
            )
        if steps >= max_steps:
            break
    if get_rank() == 0:
        out = Path(trainer.config.save_path) / "trpo_smoke"
        out.mkdir(parents=True, exist_ok=True)
        raw = (
            trainer.model.module
            if hasattr(trainer.model, "module")
            else trainer.model
        )
        raw.save_pretrained(str(out))
        logger.info("Saved TRPO smoke checkpoint to %s", out)


def main():
    args = _parse_args()
    _patch_build_and_trainer(args)
    logger.info(
        "Launching TRPO via train.main (mode=%s speculator=%s data=%s)",
        getattr(args, "trpo_mode", "tree"),
        args.speculator_type,
        args.data_path,
    )
    train_script.main(args)


if __name__ == "__main__":
    main()
