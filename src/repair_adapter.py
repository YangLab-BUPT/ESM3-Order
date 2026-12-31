import importlib
import sys

from repair_core import Budget, agent_refine, best_of_n, make_registry, summarize_runs


def load_pipeline(module_name="orderamp"):

    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        sys.exit(
            f"无法导入 {module_name}: {e}\n"
            f"把本文件放在与 pipeline 同一目录, 或用 "
            f"--pipeline_module 指定模块名。"
        )


def make_score_fn(pl):
    def score(seq):
        props = pl.compute_properties(seq)
        if props is None:
            return float("-inf")
        s, _ = pl.score_candidate(seq, props)
        return s

    score.__name__ = "score_candidate_no_novelty"
    return score


def make_regenerate_fn(
    pl,
    model,
    seq_tok,
    device,
    tok_to_aa,
    aa_to_tok,
    n_refine_steps=3,
    temperature=0.63,
    top_k=20,
    budget=None,
):

    import torch

    mask_id = seq_tok.mask_token_id

    @torch.no_grad()
    def regenerate(seq, positions):
        enc = seq_tok.encode(seq)
        if isinstance(enc, torch.Tensor):
            enc = enc.tolist()
        toks = torch.tensor([enc], dtype=torch.long, device=device)
        tp = [p + 1 for p in positions if 0 <= p < len(seq)]
        tp = [p for p in tp if 0 < p < toks.shape[1] - 1]
        if not tp:
            return seq
        for p in tp:
            toks[0, p] = mask_id
        toks = pl.confidence_iterative_generate(
            model,
            seq_tok,
            device,
            toks,
            tp,
            tok_to_aa,
            aa_to_tok,
            n_refine_steps=n_refine_steps,
            temperature=temperature,
            top_k=top_k,
        )
        out = pl.tokens_to_seq(toks, tok_to_aa)
        if budget is not None:
            budget.spend()
        return out if len(out) == len(seq) else seq

    return regenerate


def make_resample_fn(
    pl,
    model,
    seq_tok,
    device,
    tok_to_aa,
    aa_to_tok,
    mask_ratio=0.3,
    n_refine_steps=3,
    temperature=0.63,
    top_k=20,
):

    import random

    regen = make_regenerate_fn(
        pl, model, seq_tok, device, tok_to_aa, aa_to_tok, n_refine_steps, temperature, top_k
    )

    def resample(seq):
        n = len(seq)
        k = max(2, int(n * mask_ratio))
        return regen(seq, sorted(random.sample(range(n), min(k, n))))

    return resample


def refine_one(
    seq,
    mode,
    regenerate,
    resample,
    score,
    max_rounds=3,
    min_improvement=0.02,
    patience=1,
    max_ratio=0.3,
):

    if mode == "none":
        from repair_core import defect_profile, diagnose_defects, total_defect

        d = diagnose_defects(seq)
        return seq, {
            "initial_score": score(seq),
            "final_score": score(seq),
            "improved": False,
            "rounds_run": 0,
            "rounds_accepted": 0,
            "defect_profile_before": defect_profile(d),
            "defect_profile_after": defect_profile(d),
            "defect_total_before": round(total_defect(d), 4),
            "defect_total_after": round(total_defect(d), 4),
            "mode": "none",
            "trajectory": [],
            "budget": {"forward_passes": 0, "generate_calls": 0},
        }
    if mode == "bestofn":
        s, info = best_of_n(seq, resample, score, n=max_rounds)
        info["mode"] = "bestofn"
        return s, info

    bud = Budget()
    reg = make_registry(regenerate, score)
    if mode == "broad":

        from repair_core import DEFECT_TYPES, ACTIONS, choose_action

        def broad_only(
            seq_,
            defects,
            failed_types=(),
            max_positions=None,
            max_ratio_=max_ratio,
            min_positions=2,
        ):
            k = max_positions or max(min_positions, int(len(seq_) * max_ratio))
            pos = ACTIONS["broad_remask"](seq_, defects, k)
            return ("broad_remask", pos, "forced_broad") if pos else (None, [], "no_defect")

        reg.register("choose_action", broad_only, desc="强制无差别重掩")

    s, info = agent_refine(
        seq,
        regenerate,
        score,
        registry=reg,
        budget=bud,
        max_rounds=max_rounds,
        min_improvement=min_improvement,
        patience=patience,
        max_ratio=max_ratio,
        score_name="score_candidate_no_novelty",
    )
    info["mode"] = mode
    info["tool_calls"] = reg.counts()
    return s, info
