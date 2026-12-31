import argparse, csv, json, random, math, os, sys, time, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np, torch
import orderamp as pl
from species_tools import SpeciesPredictor, RepairEngine, repair_many
from mic_units import write_csv, SPECIES

ROOT = Path("data/species")
CKPT = Path("weights/esm3_order")
OLD = Path("data/external")
ARMS = {
    "none": ("retrieved", False, "none", False),
    "broad": ("retrieved", False, "broad", False),
    "bestofn": ("retrieved", False, "bestofn", False),
    "directed": ("retrieved", False, "agent", False),
    "guarded_bestofn": ("retrieved", False, "bestofn", True),
    "guarded_directed": ("retrieved", False, "agent", True),
    "random_directed": ("random", False, "agent", False),
    "random_guarded_directed": ("random", False, "agent", True),
    "planner_directed": ("retrieved", True, "agent", False),
    "planner_guarded_directed": ("retrieved", True, "agent", True),
}


def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def load_generator(ckpt=CKPT):
    from mic_multitask import load_esm3

    return load_esm3("ft", str(ckpt), "esm3_sm_open_v1", torch.device("cuda"))


def retrieve_corrected_templates(
    n=30, target="Escherichia coli", max_mic=32, max_len=24, data_path=None
):
    if data_path:
        from mic_units import curate

        triple = curate(data_path, "retrieval")[0]
    else:
        triple = torch.load(ROOT / "curated_triples.pt", weights_only=False)["train"]
    ti = SPECIES.index(target)
    pool = []
    for seq, yy in triple.items():
        if not 10 <= len(seq) <= max_len or "C" in seq:
            continue
        mic = 10 ** yy[ti]
        if mic > max_mic:
            continue
        others = [yy[i] for i in range(3) if i != ti]
        spec = 10 ** (sum(others) / 2 - yy[ti])
        props = pl.compute_properties(seq)
        ch = props["net_charge"]
        charge = 1 if 2 <= ch <= 7 else 0.5 if 1 <= ch <= 9 else 0
        score = (
            3 * max(0, 1 - mic / max_mic)
            + 2 * min(1, spec / 10)
            + 1.5 * min(1, props["hydrophobic_moment"] / 0.5)
            + charge
        ) / 7.5
        pool.append(
            dict(sequence=seq, mic=mic, specificity=spec, template_score=score, props=props)
        )
    pool.sort(key=lambda x: x["template_score"], reverse=True)
    if len(pool) < n:
        raise ValueError(f"Only {len(pool)} eligible templates")
    selected = pl.diverse_template_selection(pool, n=n, n_seed=min(5, n))
    for i, t in enumerate(selected):
        t["source_id"] = f"T{i+1:03d}"
    return selected


def prepare():
    retrieved = retrieve_corrected_templates()
    triple = torch.load(ROOT / "curated_triples.pt", weights_only=False)["train"]
    allseq = list(triple)
    rng = random.Random(20261114)
    used = {t["sequence"] for t in retrieved}
    random_templates = []
    for t in retrieved:
        pool = [
            s for s in allseq if len(s) == len(t["sequence"]) and "C" not in s and s not in used
        ]
        if not pool:
            raise ValueError("Insufficient exact-length random template support")
        seq = rng.choice(sorted(pool))
        used.add(seq)
        random_templates.append(
            dict(
                source_id=t["source_id"],
                sequence=seq,
                mic=10 ** triple[seq][0],
                props=pl.compute_properties(seq),
            )
        )
    torch.save(dict(retrieved=retrieved, random=random_templates), ROOT / "templates.pt")
    rows = []
    for source, tt in [("retrieved", retrieved), ("random", random_templates)]:
        for t in tt:
            yy = triple[t["sequence"]]
            rows.append(
                dict(
                    source=source,
                    template_id=t["source_id"],
                    sequence=t["sequence"],
                    length=len(t["sequence"]),
                    measured_mic_ecoli_uM=10 ** yy[0],
                    measured_mic_saureus_uM=10 ** yy[1],
                    measured_mic_bsubtilis_uM=10 ** yy[2],
                    measured_specificity_ratio=10 ** ((yy[1] + yy[2]) / 2 - yy[0]),
                )
            )
    write_csv(ROOT / "csv/templates.csv", rows)

    (ROOT / "hydramp_templates.json").write_text(
        json.dumps(dict(target="Escherichia coli", templates=retrieved), indent=2)
    )
    config = [
        dict(parameter=k, value=v)
        for k, v in dict(
            seeds="42,43,44",
            n_templates=30,
            variants_per_template=20,
            max_template_len=24,
            mask_ratio=0.5,
            initial_decode_steps=5,
            repair_rounds=3,
            repair_decode_steps=3,
            repair_ratio=0.3,
            guard_tolerance_log10=0.0,
            target="Escherichia coli",
            max_target_mic_uM=32,
            minimum_specificity_ratio=1,
            minimum_individual_offtarget_ratio=1,
            planner_memory="disabled in paired benchmark; physics-based per-template planning only",
            exact_train_filter="applied to final selected candidates for every method; raw outputs retained",
            comparison="active internal controls have 3 proposals and matched generator sequence-forward budgets; tool costs separate",
            external_baseline="HydrAMP re-generated for corrected templates; AMP-Diffusion-8M and AMPGAN reuse stored immutable raw outputs, rescored with new heads",
        ).items()
    ]
    write_csv(ROOT / "csv/experiment_config.csv", config)
    print("Prepared corrected retrieval/random templates", flush=True)


def make_bank(
    engine,
    templates,
    seed,
    planner=False,
    n_variants=20,
    default_ratio=0.5,
    steps=5,
    strategy="random",
    kmer_k=3,
    temperature=0.8,
    top_k=20,
):
    rng = random.Random(seed)
    seqs = []
    pos = []
    metadata = []
    for t in templates:
        ratio, _ = (
            pl.plan_mask_ratio(t["props"], history=None, default=default_ratio)
            if planner
            else (default_ratio, "fixed")
        )
        for vi in range(n_variants):
            seq = t["sequence"]
            if strategy == "kmer":
                random.seed(seed * 100000 + len(metadata))
                pp = pl.select_mask_positions_kmer(list(range(len(seq))), ratio, k=kmer_k)
            else:
                pp = sorted(rng.sample(range(len(seq)), max(1, int(len(seq) * ratio))))
            seqs.append(seq)
            pos.append(pp)
            metadata.append(
                dict(template_id=t["source_id"], variant=vi, template=seq, mask_ratio=ratio)
            )
    engine.reset()
    initial = engine.regenerate(
        seqs, pos, steps=steps, temperature=temperature, seed=seed, top_k=top_k
    )
    usage = dict(
        generator_batch_forward_calls=engine.batch_calls,
        generator_sequence_forward_equivalents=engine.sequence_forward_equivalents,
    )
    for x, p in zip(metadata, pos):
        x["initial_mask_positions"] = json.dumps(p)
    return initial, metadata, usage


def run_single_pipeline(args, pipeline_module):

    if min(args.n_templates, args.n_variants, args.n_output, args.n_refine_steps) < 1:
        raise ValueError("Template, variant, output and decoding-step counts must be positive")
    if (
        args.max_mic <= 0
        or args.mic_tolerance_log10 < 0
        or args.top_k < 1
        or args.temperature <= 0
    ):
        raise ValueError("MIC cutoff must be positive and tolerance nonnegative")
    target = " ".join(args.target_species.split()[:2]) if args.target_species else ""
    if target not in SPECIES:
        raise ValueError("The deployed head supports only: " + ", ".join(SPECIES))
    ck = torch.load(args.mic_head, map_location="cpu", weights_only=False)
    actual = hashlib.sha256(
        (Path(args.ft_ckpt) / "adapter_model.safetensors").read_bytes()
    ).hexdigest()
    if actual != ck.get("encoder_sha256"):
        raise ValueError("Generator checkpoint differs from predictor encoder checkpoint")
    if ck.get("embedding_policy") != "exact-length batches without padding":
        raise ValueError("Use the stable-input head")
    if not args.amp_data:
        raise ValueError("--amp_data required")
    tt = retrieve_corrected_templates(
        args.n_templates, target, args.max_mic, args.max_template_len, args.amp_data
    )
    model, tok = load_generator(args.ft_ckpt)
    engine = RepairEngine(pipeline_module, model, tok)
    from species_tools import extract_stable_embeddings

    cache = torch.load(ROOT / "embeddings_ft.pt", map_location="cpu", weights_only=False)["val"]
    probe = extract_stable_embeddings(cache["sequences"][:8], model, tok, batch_size=8)
    rel = float((probe - cache["embeddings"][:8]).norm() / cache["embeddings"][:8].norm())
    if rel > 5e-4:
        raise ValueError(f"Deployed encoder implementation differs from head features: {rel}")
    print(f"Predictor encoder consistency relative error: {rel}", flush=True)

    predictor = SpeciesPredictor(args.mic_head, model, tok, target=target)
    initial, meta, bank_usage = make_bank(
        engine,
        tt,
        args.seed,
        args.use_planner,
        args.n_variants,
        args.mask_ratio,
        args.n_refine_steps,
        args.mask_strategy,
        args.kmer_k,
        args.temperature,
        args.top_k,
    )
    result, traces, usage = repair_many(
        initial,
        engine,
        predictor,
        mode=args.refine_mode,
        guard=args.mic_guard,
        rounds=args.refine_rounds,
        seed=args.seed,
        tolerance=args.mic_tolerance_log10,
        temperature=args.temperature * 0.9,
        top_k=args.top_k,
    )
    preds = predictor.predict([x["sequence"] for x in result])
    before_preds = predictor.predict(initial)
    train = {x.get("sequence", "").strip().upper() for x in json.load(open(args.amp_data))}
    for row, mm, pp, bb in zip(result, meta, preds, before_preds):
        row.update(mm)
        row.update({"ft_" + k: v for k, v in pp.items()})
        row.update({"before_ft_" + k: v for k, v in bb.items()})
        row["seed"] = args.seed
        row["train_exact"] = int(row["sequence"] in train)
        row["final_eligible"] = int(
            not row["train_exact"]
            and pp["target_logmic"] <= math.log10(args.max_mic)
            and pp["log_specificity"] > 0
            and pp["min_log_specificity"] > 0
        )
    out = (
        Path(args.output_dir)
        if args.output_dir
        else ROOT / "single_runs" / f'{target.replace(" ","_")}_s{args.seed}'
    )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "all_candidates_species.csv", result)
    write_csv(out / "repair_trajectory_species.csv", traces)
    eligible = sorted(
        [r for r in result if r["final_eligible"]], key=lambda x: -x["score_common"]
    )
    selected = []
    seen = set()
    for row in eligible:
        if row["sequence"] not in seen:
            selected.append(row)
            seen.add(row["sequence"])
        if len(selected) >= args.n_output:
            break
    with (out / "selected_candidates_species.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(selected)
    write_csv(
        out / "run_budget_species.csv",
        [
            dict(
                **usage,
                **{"initial_" + k: v for k, v in bank_usage.items()},
                n_candidates=len(result),
                n_selected=len(selected),
                mic_guard=int(args.mic_guard),
            )
        ],
    )
    print(
        f"Species saved CSV: {out}; {len(selected)} eligible unique candidates (no fallback if fewer than requested)",
        flush=True,
    )


def run_seed(seed, smoke=False):
    model, tok = load_generator()
    engine = RepairEngine(pl, model, tok)
    predictor = SpeciesPredictor(Path("weights/heads/ft_multitask.pt"), model, tok)

    cache = torch.load(ROOT / "embeddings_ft.pt", map_location="cpu", weights_only=False)
    seqs = cache["val"]["sequences"][:8]
    from species_tools import extract_stable_embeddings

    current = extract_stable_embeddings(seqs, model, tok, batch_size=8)
    expected = cache["val"]["embeddings"][:8]
    rel = float((current - expected).norm() / expected.norm())
    if rel > 5e-4:
        raise ValueError(f"Cached/active encoder mismatch: relative error {rel}")
    tt = torch.load(ROOT / "templates.pt", weights_only=False)
    banks = {}
    usage_rows = []
    allrows = []
    alltraces = []
    for source, planner in [("retrieved", False), ("random", False), ("retrieved", True)]:
        init, meta, usage = make_bank(
            engine,
            tt[source][:2] if smoke else tt[source],
            seed,
            planner,
            n_variants=2 if smoke else 20,
        )
        banks[source, planner] = (init, meta, usage)
    for arm, (source, planner, mode, guard) in ARMS.items():
        init, meta, bank_usage = banks[source, planner]
        predictor.cache.clear()
        result, traces, usage = repair_many(
            init, engine, predictor, mode=mode, guard=guard, rounds=3, seed=seed, tolerance=0.0
        )

        prior_batches = predictor.batch_calls
        prior_sequences = predictor.sequence_encodings
        final_preds = predictor.predict([x["sequence"] for x in result])
        before_preds = predictor.predict(init)
        for row, mm, pp, bb in zip(result, meta, final_preds, before_preds):
            row.update(mm)
            row.update(
                method=arm,
                seed=seed,
                source=source,
                planner=int(planner),
                guard=int(guard),
                mode=mode,
            )
            row.update({"ft_" + k: v for k, v in pp.items()})
            row.update({"before_ft_" + k: v for k, v in bb.items()})
            row["defect_reduction"] = row["defect_before"] - row["defect_after"]
            row["score_gain"] = row["score_common"] - row["score_before"]
            row["identity"] = sum(
                a == b for a, b in zip(row["sequence"], row["template"])
            ) / len(row["template"])
            allrows.append(row)
        for trace in traces:
            trace.update(
                method=arm,
                seed=seed,
                template_id=meta[trace["candidate_index"]]["template_id"],
                variant=meta[trace["candidate_index"]]["variant"],
            )
            alltraces.append(trace)
        usage_rows.append(
            dict(
                method=arm,
                seed=seed,
                **usage,
                initial_generator_batch_calls=bank_usage["generator_batch_forward_calls"],
                initial_generator_sequence_equivalents=bank_usage[
                    "generator_sequence_forward_equivalents"
                ],
                final_audit_batch_calls=predictor.batch_calls - prior_batches,
                final_audit_sequence_encodings=predictor.sequence_encodings - prior_sequences,
                cache_encoder_relative_error=rel,
                n_candidates=len(result),
            )
        )
        print("DONE", seed, arm, usage_rows[-1], flush=True)
    suffix = "_smoke" if smoke else ""
    write_csv(ROOT / f"csv/internal_candidates_seed{seed}{suffix}.csv", allrows)
    write_csv(ROOT / f"csv/internal_trajectory_seed{seed}{suffix}.csv", alltraces)
    write_csv(ROOT / f"csv/internal_usage_seed{seed}{suffix}.csv", usage_rows)


def export_external():
    rows = []
    for seed in [42, 43, 44]:
        for method, tag in [("AMP-Diffusion-8M", "ampdiff"), ("AMPGAN-GramNeg", "ampgan")]:
            path = OLD / f"runs/{tag}_seed{seed}.json"
            data = json.loads(path.read_text())
            for i, x in enumerate(data):
                rows.append(
                    dict(
                        method=method,
                        seed=seed,
                        candidate_index=i,
                        template_id="",
                        variant=i,
                        template="",
                        sequence=x["sequence"],
                        source_snapshot=str(path),
                        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )
        path = ROOT / f"hydramp_seed{seed}.json"
        data = json.loads(path.read_text())
        for i, x in enumerate(data):
            rows.append(
                dict(
                    method="HydrAMP",
                    seed=seed,
                    candidate_index=i,
                    template_id=x["template_id"],
                    variant=i,
                    template=x["template"],
                    sequence=x["sequence"],
                    source_snapshot=str(path),
                    source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
    write_csv(ROOT / "csv/external_candidates.csv", rows)


def main_cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["prepare", "run", "external"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if a.command == "prepare":
        prepare()
    elif a.command == "run":
        run_seed(a.seed, a.smoke)
    else:
        export_external()


if __name__ == "__main__":
    main_cli()
