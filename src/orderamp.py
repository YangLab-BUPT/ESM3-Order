import argparse, json, os, random, sys, time
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F

from repair_adapter import make_regenerate_fn, make_resample_fn, make_score_fn, refine_one
from repair_core import print_summary as _agent_print
from repair_core import summarize_runs as _agent_summarize

AA_SET = set("ACDEFGHIKLMNPQRSTVWY")
AA_LIST = sorted("ACDEFGHIKLMNPQRSTVWY")
SEED = 42

_AGENT_CFG = {"mode": "agent"}

HYDROPHOBICITY = {
    "A": 1.8,
    "C": 2.5,
    "D": -3.5,
    "E": -3.5,
    "F": 2.8,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "K": -3.9,
    "L": 3.8,
    "M": 1.9,
    "N": -3.5,
    "P": -1.6,
    "Q": -3.5,
    "R": -4.5,
    "S": -0.8,
    "T": -0.7,
    "V": 4.2,
    "W": -0.9,
    "Y": -1.3,
}

EISENBERG = {
    "A": 0.62,
    "C": 0.29,
    "D": -0.90,
    "E": -0.74,
    "F": 1.19,
    "G": 0.48,
    "H": -0.40,
    "I": 1.38,
    "K": -1.50,
    "L": 1.06,
    "M": 0.64,
    "N": -0.78,
    "P": 0.12,
    "Q": -0.85,
    "R": -2.53,
    "S": -0.18,
    "T": -0.05,
    "V": 1.08,
    "W": 0.81,
    "Y": 0.26,
}

CHARGE_MAP = {"K": 1, "R": 1, "H": 0.5, "D": -1, "E": -1}
HYDROPHOBIC_AA = set("AILMFVW")
BANNED_AA = set("C")


def compute_hydrophobic_moment(seq, angle=100):

    n = len(seq)
    if n == 0:
        return 0.0
    angle_rad = np.radians(angle)
    ss, sc = 0.0, 0.0
    for i, aa in enumerate(seq):
        h = EISENBERG.get(aa, 0)
        ss += h * np.sin(i * angle_rad)
        sc += h * np.cos(i * angle_rad)
    return np.sqrt(ss**2 + sc**2) / n


def compute_properties(seq):
    if not seq or not all(c in AA_SET for c in seq):
        return None
    n = len(seq)
    charge = sum(CHARGE_MAP.get(c, 0) for c in seq)
    return {
        "length": n,
        "net_charge": charge,
        "charge_density": charge / n,
        "hydrophobic_moment": compute_hydrophobic_moment(seq),
        "mean_hydrophobicity": sum(HYDROPHOBICITY.get(c, 0) for c in seq) / n,
        "frac_positive": sum(1 for c in seq if c in "KR") / n,
        "frac_hydrophobic": sum(1 for c in seq if c in HYDROPHOBIC_AA) / n,
    }


def helix_amphipathic_score(seq, periodicity=3.6):

    n = len(seq)
    if n == 0:
        return 0.0
    correct = 0
    for i, aa in enumerate(seq):
        angle = (i * 360.0 / periodicity) % 360.0
        is_hydro_face = angle < 180
        if is_hydro_face and aa in HYDROPHOBIC_AA:
            correct += 1
        elif not is_hydro_face and aa not in HYDROPHOBIC_AA:
            correct += 1
    return correct / n


def mean_pool(hidden, mask):
    m = mask.unsqueeze(-1).float()
    return F.normalize((hidden * m).sum(1) / m.sum(1).clamp(min=1), p=2, dim=-1)


@torch.no_grad()
def extract_embeddings(model, seq_tok, sequences, device, batch_size=32):
    model.eval()
    pad_id = seq_tok.pad_token_id
    all_e = []
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i : i + batch_size]
        enc = [seq_tok.encode(s) for s in batch]
        if enc and isinstance(enc[0], torch.Tensor):
            enc = [e.tolist() for e in enc]
        ml = max(len(e) for e in enc)
        ids = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros(len(batch), ml, dtype=torch.bool, device=device)
        for j, e in enumerate(enc):
            ids[j, : len(e)] = torch.tensor(e, device=device)
            msk[j, : len(e)] = True
        out = model(sequence_tokens=ids)
        all_e.append(mean_pool(out.embeddings, msk).cpu().float())
    return torch.cat(all_e, 0).numpy()


def build_token_aa_maps(seq_tok):
    tok_to_aa, aa_to_tok = {}, {}
    for aa in AA_SET:
        enc = seq_tok.encode(aa)
        if isinstance(enc, torch.Tensor):
            enc = enc.tolist()
        if len(enc) >= 3:
            tid = enc[1]
            tok_to_aa[tid] = aa
            aa_to_tok[aa] = tid
    return tok_to_aa, aa_to_tok


def select_mask_positions_random(aa_positions, mask_ratio):

    n_mask = max(1, int(len(aa_positions) * mask_ratio))
    return sorted(random.sample(aa_positions, n_mask))


def select_mask_positions_kmer(aa_positions, mask_ratio, k=3):

    n = len(aa_positions)
    n_mask = max(k, int(n * mask_ratio))

    max_start = n - k
    if max_start < 0:
        return list(aa_positions)

    n_blocks = max(1, n_mask // k)

    selected_positions = set()
    attempts = 0
    while len(selected_positions) < n_mask and attempts < n_blocks * 10:
        start = random.randint(0, max_start)
        block = [aa_positions[start + j] for j in range(k) if start + j < n]
        if not selected_positions.intersection(block):
            selected_positions.update(block)
        attempts += 1

    remaining = [p for p in aa_positions if p not in selected_positions]
    while len(selected_positions) < n_mask and remaining:
        p = random.choice(remaining)
        selected_positions.add(p)
        remaining.remove(p)

    return sorted(selected_positions)


def _uh_bucket(uh):
    if uh < 0.25:
        return "low"
    if uh < 0.45:
        return "mid"
    return "high"


def _new_history():

    return {
        "per_template": {},
        "repair_success_by_uh": {
            "low": {"n": 0, "success": 0},
            "mid": {"n": 0, "success": 0},
            "high": {"n": 0, "success": 0},
        },
    }


def _record_history(history, template_seq, template_props, entry):
    if history is None:
        return
    history["per_template"].setdefault(template_seq, []).append(entry)
    if template_props is not None:
        bucket = _uh_bucket(template_props.get("hydrophobic_moment", 0.0))
        history["repair_success_by_uh"][bucket]["n"] += 1
        if entry.get("improved", False):
            history["repair_success_by_uh"][bucket]["success"] += 1


def plan_mask_ratio(template_props, history=None, default=0.5):

    if template_props is None:
        return default, "no_props"
    uh = template_props.get("hydrophobic_moment", 0.0)
    charge = template_props.get("net_charge", 0.0)
    reasons = []

    if uh >= 0.45:
        ratio = 0.3
        reasons.append(f"uH={uh:.2f}>=0.45->0.3")
    elif uh < 0.25:
        ratio = 0.7
        reasons.append(f"uH={uh:.2f}<0.25->0.7")
    elif charge > 7 or charge < 1:
        ratio = 0.7
        reasons.append(f"charge={charge:+.1f}->0.7")
    else:
        ratio = default
        reasons.append(f"uH={uh:.2f},charge={charge:+.1f}->default")

    if history is not None:
        bucket = _uh_bucket(uh)
        stats = history["repair_success_by_uh"].get(bucket)
        if stats and stats["n"] >= 5:
            rate = stats["success"] / stats["n"]
            if rate < 0.3 and ratio > 0.3:
                ratio = max(0.3, ratio - 0.2)
                reasons.append(f"history[{bucket}]rate={rate:.2f}<0.3->降档")

    return ratio, "; ".join(reasons)


@torch.no_grad()
def confidence_iterative_generate(
    model,
    seq_tok,
    device,
    tokens,
    mask_positions,
    tok_to_aa,
    aa_to_tok,
    n_refine_steps=5,
    temperature=0.8,
    top_k=20,
):
    aa_token_ids = list(aa_to_tok.values())
    aa_id_tensor = torch.tensor(aa_token_ids, device=device, dtype=torch.long)

    banned_tids = {aa_to_tok.get(a) for a in BANNED_AA} - {None}

    tokens = tokens.clone()
    remaining = set(mask_positions)
    positions_per_step = max(1, len(mask_positions) // n_refine_steps)

    for step in range(n_refine_steps + 2):
        if not remaining:
            break

        out = model(sequence_tokens=tokens)
        logits = out.sequence_logits.float()

        pos_list = list(remaining)
        confidences = []
        sampled_tids = []

        for pos in pos_list:
            aa_logits = logits[0, pos][aa_id_tensor] / temperature

            for ban_tid in banned_tids:
                if ban_tid in aa_token_ids:
                    ban_idx = aa_token_ids.index(ban_tid)
                    aa_logits[ban_idx] = float("-inf")

            aa_probs = F.softmax(aa_logits, dim=-1)

            topk_probs, topk_idx = aa_probs.topk(min(top_k, len(aa_probs)))
            topk_probs = topk_probs / topk_probs.sum()
            chosen_idx = torch.multinomial(topk_probs, 1).item()
            chosen_aa_idx = topk_idx[chosen_idx].item()
            chosen_tid = aa_token_ids[chosen_aa_idx]

            confidences.append(aa_probs.max().item())
            sampled_tids.append(chosen_tid)

        n_unmask = positions_per_step if step < n_refine_steps - 1 else len(pos_list)
        n_unmask = min(n_unmask, len(pos_list))

        sorted_indices = sorted(
            range(len(pos_list)), key=lambda i: confidences[i], reverse=True
        )
        for i in sorted_indices[:n_unmask]:
            pos = pos_list[i]
            tokens[0, pos] = sampled_tids[i]
            remaining.discard(pos)

    return tokens


@torch.no_grad()
def generate_template_variant(
    model,
    seq_tok,
    device,
    template,
    tok_to_aa,
    aa_to_tok,
    mask_ratio=0.5,
    mask_strategy="random",
    kmer_k=3,
    n_refine_steps=5,
    temperature=0.8,
    top_k=20,
):
    mask_id = seq_tok.mask_token_id
    enc = seq_tok.encode(template)
    if isinstance(enc, torch.Tensor):
        enc = enc.tolist()

    aa_positions = list(range(1, len(enc) - 1))

    if mask_strategy == "kmer":
        mask_positions = select_mask_positions_kmer(aa_positions, mask_ratio, k=kmer_k)
    else:
        mask_positions = select_mask_positions_random(aa_positions, mask_ratio)

    tokens = torch.tensor([enc], dtype=torch.long, device=device)
    for p in mask_positions:
        tokens[0, p] = mask_id

    tokens = confidence_iterative_generate(
        model,
        seq_tok,
        device,
        tokens,
        mask_positions,
        tok_to_aa,
        aa_to_tok,
        n_refine_steps=n_refine_steps,
        temperature=temperature,
        top_k=top_k,
    )

    return tokens


def tokens_to_seq(tokens, tok_to_aa):
    seq = ""
    for p in range(1, tokens.shape[1] - 1):
        tid = tokens[0, p].item()
        aa = tok_to_aa.get(tid, "")
        seq += aa
    return seq


def diagnose_positions(seq):
    n = len(seq)
    scores = [0.0] * n

    run_start = None
    for i in range(n):
        if seq[i] in HYDROPHOBIC_AA:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None:
                run_len = i - run_start
                if run_len > 4:
                    penalty = min(1.0, (run_len - 4) * 0.3)
                    for j in range(run_start, i):
                        scores[j] += penalty
            run_start = None
    if run_start is not None:
        run_len = n - run_start
        if run_len > 4:
            penalty = min(1.0, (run_len - 4) * 0.3)
            for j in range(run_start, n):
                scores[j] += penalty

    run_start = None
    for i in range(n):
        if seq[i] not in HYDROPHOBIC_AA:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None:
                run_len = i - run_start
                if run_len > 5:
                    penalty = min(1.0, (run_len - 5) * 0.25)
                    for j in range(run_start, i):
                        scores[j] += penalty
            run_start = None
    if run_start is not None:
        run_len = n - run_start
        if run_len > 5:
            penalty = min(1.0, (run_len - 5) * 0.25)
            for j in range(run_start, n):
                scores[j] += penalty

    w = 5
    for i in range(n - w + 1):
        window = seq[i : i + w]
        n_pos = sum(1 for c in window if c in "KRH")
        if n_pos >= 3:
            penalty = (n_pos - 2) * 0.3
            for j in range(i, i + w):
                if seq[j] in "KRH":
                    scores[j] += penalty

    if n >= 8:
        periodicity = 3.6
        for i in range(n):
            angle = (i * 360.0 / periodicity) % 360.0
            is_hydro_face = angle < 180
            if is_hydro_face and seq[i] not in HYDROPHOBIC_AA and seq[i] in "DEKR":
                scores[i] += 0.4
            elif not is_hydro_face and seq[i] in HYDROPHOBIC_AA:
                scores[i] += 0.2

    n_term = seq[: min(5, n)]
    c_term = seq[max(0, n - 5) :]
    if not any(c in "KR" for c in n_term):
        for i in range(min(3, n)):
            if seq[i] not in "KR":
                scores[i] += 0.2
    if not any(c in "KR" for c in c_term):
        for i in range(max(0, n - 3), n):
            if seq[i] not in "KR":
                scores[i] += 0.2

    return scores


def select_positions_to_remask(seq, problem_scores, min_positions=2, max_ratio=0.3):
    n = len(seq)
    max_pos = max(min_positions, int(n * max_ratio))
    problematic = [(i, s) for i, s in enumerate(problem_scores) if s > 0.3]
    if not problematic:
        return []
    problematic.sort(key=lambda x: x[1], reverse=True)
    return sorted([i for i, _ in problematic[:max_pos]])


@torch.no_grad()
def iterative_refine(
    model,
    seq_tok,
    device,
    tokens,
    tok_to_aa,
    aa_to_tok,
    max_rounds=3,
    n_refine_steps=3,
    temperature=0.7,
    top_k=20,
    min_improvement=0.02,
):

    mask_id = seq_tok.mask_token_id
    best_tokens = tokens.clone()
    best_seq = tokens_to_seq(best_tokens, tok_to_aa)
    best_props = compute_properties(best_seq)
    best_score, _ = score_candidate(best_seq, best_props) if best_props else (0.0, {})
    initial_score = best_score

    rounds_applied = 0
    for round_i in range(max_rounds):
        current_seq = tokens_to_seq(best_tokens, tok_to_aa)
        problem_scores = diagnose_positions(current_seq)
        remask_positions = select_positions_to_remask(current_seq, problem_scores)
        if not remask_positions:
            break

        trial_tokens = best_tokens.clone()
        token_positions = [p + 1 for p in remask_positions]
        for p in token_positions:
            if 0 < p < trial_tokens.shape[1] - 1:
                trial_tokens[0, p] = mask_id

        valid_positions = [p for p in token_positions if 0 < p < trial_tokens.shape[1] - 1]
        trial_tokens = confidence_iterative_generate(
            model,
            seq_tok,
            device,
            trial_tokens,
            valid_positions,
            tok_to_aa,
            aa_to_tok,
            n_refine_steps=n_refine_steps,
            temperature=temperature,
            top_k=top_k,
        )

        new_seq = tokens_to_seq(trial_tokens, tok_to_aa)
        new_props = compute_properties(new_seq)
        if new_props is None:
            break
        new_score, _ = score_candidate(new_seq, new_props)
        if new_score > best_score + min_improvement:
            best_tokens = trial_tokens
            best_seq = new_seq
            best_score = new_score
            rounds_applied += 1

    return (best_tokens, rounds_applied, rounds_applied > 0, initial_score, best_score)


def edit_distance(s1, s2):
    m, n = len(s1), len(s2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if s1[i - 1] == s2[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def diverse_template_selection(all_templates, n=30, n_seed=5):
    if len(all_templates) <= n:
        return all_templates
    sort_key = (
        (lambda x: x.get("template_score", 0))
        if "template_score" in all_templates[0]
        else (lambda x: -x["mic"])
    )
    sorted_t = sorted(all_templates, key=sort_key, reverse=True)
    selected = sorted_t[:n_seed]
    remaining = sorted_t[n_seed:]
    while len(selected) < n and remaining:
        best_idx, best_combined = -1, -1
        for ri, r in enumerate(remaining):
            min_d = min(edit_distance(r["sequence"], s["sequence"]) for s in selected)
            t_score = r.get("template_score", 0.5)
            combined = min_d * (0.5 + t_score)
            if combined > best_combined:
                best_combined = combined
                best_idx = ri
        selected.append(remaining.pop(best_idx))
    return selected


def _parse_target_input(target_species):
    parts = target_species.strip().lower().split()
    genus = parts[0] if parts else ""
    species = " ".join(parts[:2]) if len(parts) >= 2 else genus
    strain = " ".join(parts) if len(parts) >= 3 else None
    return strain, species, genus


def _match_level(sp_string, strain, species, genus):
    sp = sp_string.lower().strip()
    if strain and (strain in sp or sp.startswith(strain)):
        return "strain"
    if species in sp or sp.startswith(species):
        return "species"
    if genus and sp.startswith(genus):
        return "genus"
    return None


def _extract_all_activities(item):
    results = []
    activities = item.get("activities", [])
    if activities:
        for act in activities:
            sp = act.get("target_species", "")
            if not sp:
                continue
            if act.get("measure") != "MIC":
                continue
            val = act.get("value")
            qualifier = act.get("qualifier", "=")
            results.append(
                {
                    "species": sp,
                    "mic": val,
                    "is_greater_than": (qualifier == ">"),
                }
            )
    else:
        tags = item.get("condition_tags", {})
        sp = tags.get("species", "")
        if sp:
            mic = item.get("mic_value") or tags.get("mic_value")
            results.append(
                {
                    "species": sp,
                    "mic": mic,
                    "is_greater_than": False,
                }
            )
    return results


def compute_specificity(activities, strain, species, genus, max_mic=32):
    target_mic = None
    target_has_gt = False
    target_level = None
    other_mics = []

    for act in activities:
        level = _match_level(act["species"], strain, species, genus)
        if level in ("strain", "species"):
            if act["mic"] is not None:
                if act.get("is_greater_than", False):
                    target_has_gt = True
                else:
                    if target_mic is None or act["mic"] < target_mic:
                        target_mic = act["mic"]
            if target_level is None or (level == "strain" and target_level != "strain"):
                target_level = level
        elif level is None:
            if act["mic"] is not None:
                if act.get("is_greater_than", False):
                    other_mics.append(act["mic"] * 2)
                else:
                    other_mics.append(act["mic"])

    if target_mic is None:
        target_mic = 999
    if target_level is None:
        target_level = "species"

    if target_mic >= 500:
        specificity = 0.0
    elif other_mics:
        mean_other = np.mean(other_mics)
        specificity = mean_other / max(target_mic, 0.1)
    else:
        specificity = 100.0

    return target_mic, specificity, target_level, len(other_mics)


def retrieve_templates(data_path, target_species, n=30, max_mic=32):
    with open(data_path) as f:
        raw = json.load(f)

    strain, species, genus = _parse_target_input(target_species)
    print(
        f"  Target parsing: strain={strain or '(none)'}, " f"species={species}, genus={genus}"
    )

    all_cands = []

    for item in raw:
        seq = item.get("sequence", "").strip()
        if not (10 <= len(seq) <= 50 and all(c in AA_SET for c in seq)):
            continue
        if "C" in seq:
            continue

        activities = _extract_all_activities(item)
        if not activities:
            continue

        has_match = any(
            _match_level(a["species"], strain, species, genus) in ("strain", "species")
            for a in activities
        )
        if not has_match:
            has_genus = any(
                _match_level(a["species"], strain, species, genus) == "genus"
                for a in activities
            )
            if not has_genus:
                continue

        target_mic, specificity, match_level, n_other = compute_specificity(
            activities, strain, species, genus, max_mic
        )

        if target_mic > max_mic:
            continue

        all_cands.append(
            {
                "sequence": seq,
                "mic": target_mic,
                "specificity": specificity,
                "match_level": match_level,
                "n_other_species": n_other,
                "source_id": item.get("id", item.get("source_id", "")),
            }
        )

    strain_cands = [c for c in all_cands if c["match_level"] == "strain"]
    species_cands = [c for c in all_cands if c["match_level"] in ("strain", "species")]
    genus_cands = all_cands

    if strain_cands and len(strain_cands) >= 5:
        pool = strain_cands
        level_used = "strain"
    elif species_cands:
        pool = species_cands
        level_used = "species"
    else:
        pool = genus_cands
        level_used = "genus"

    seen = set()
    unique = []
    for c in pool:
        if c["sequence"] not in seen:
            seen.add(c["sequence"])
            unique.append(c)

    print(f"  Matched at {level_used} level: {len(unique)} unique templates")
    print(
        f"    (strain={len(strain_cands)}, species={len(species_cands)}, "
        f"genus={len(genus_cands)})"
    )

    if not unique:
        if max_mic < 128:
            return retrieve_templates(data_path, target_species, n, max_mic=128)
        all_species = set()
        for item in raw:
            for a in _extract_all_activities(item):
                if a["species"]:
                    all_species.add(a["species"])
        print(f"  No templates found! Available species ({len(all_species)} total):")
        matched_sp = [s for s in sorted(all_species) if genus in s.lower()]
        for s in (matched_sp or sorted(all_species))[:20]:
            print(f"    - {s}")
        return []

    for c in unique:
        props = compute_properties(c["sequence"])
        mic_score = max(0, 1.0 - c["mic"] / max_mic) if c["mic"] < 500 else 0.0
        spec_score = min(1.0, c["specificity"] / 10.0)
        uh_score = min(1.0, props["hydrophobic_moment"] / 0.5) if props else 0.0
        charge = props["net_charge"] if props else 0
        charge_score = 1.0 if 2 <= charge <= 7 else 0.5 if 1 <= charge <= 9 else 0.0

        c["template_score"] = (
            mic_score * 3.0 + spec_score * 2.0 + uh_score * 1.5 + charge_score * 1.0
        ) / 7.5

        c["props"] = props

    unique.sort(key=lambda x: x["template_score"], reverse=True)

    print(f"\n  Top templates by score:")
    print(
        f"    {'#':>3} {'序列':<30} {'MIC':>6} {'spec':>6} "
        f"{'uH':>6} {'charge':>7} {'level':>7} {'t_score':>8}"
    )
    print(f"    {'─'*80}")
    for i, c in enumerate(unique[: min(15, len(unique))]):
        seq_d = c["sequence"][:27] + "..." if len(c["sequence"]) > 27 else c["sequence"]
        pr = c.get("props") or {}
        print(
            f"    {i+1:3d} {seq_d:<30} {c['mic']:>6.1f} "
            f"{c['specificity']:>6.1f} "
            f"{pr.get('hydrophobic_moment', 0):>6.3f} "
            f"{pr.get('net_charge', 0):>+6.1f} "
            f"{c['match_level']:>7} "
            f"{c['template_score']:>7.3f}"
        )

    selected = diverse_template_selection(unique, n=n)
    print(
        f"\n  Selected {len(selected)} diverse templates "
        f"(specificity: {np.mean([s['specificity'] for s in selected]):.2f}x avg)"
    )
    return selected


def score_window(subseq):
    props = compute_properties(subseq)
    if props is None:
        return -1, props
    uh = props["hydrophobic_moment"]
    charge = props["net_charge"]
    amphi = helix_amphipathic_score(subseq)

    if 2 <= charge <= 6:
        cs = 1.0
    elif 1 <= charge <= 8:
        cs = 0.5
    else:
        cs = 0.0

    score = uh * 3.0 + cs * 2.0 + amphi * 1.5
    return score, props


def extract_best_window(seq, target_len=20, min_len=12, max_len=30):
    if len(seq) <= max_len:
        score, props = score_window(seq)
        return seq, score, props

    best_window = None
    best_score = -1
    best_props = None

    for wlen in range(min_len, min(max_len + 1, len(seq) + 1)):
        for start in range(len(seq) - wlen + 1):
            window = seq[start : start + wlen]
            if "C" in window:
                continue
            if not all(c in AA_SET for c in window):
                continue
            score, props = score_window(window)
            if score > best_score:
                best_score = score
                best_window = window
                best_props = props

    return best_window, best_score, best_props


def _read_sequences_from_file(file_path):
    sequences = []
    if file_path.endswith((".fasta", ".fa")):
        current_seq = ""
        current_id = ""
        with open(file_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if current_seq:
                        sequences.append({"sequence": current_seq, "id": current_id})
                    current_id = line[1:].split()[0]
                    current_seq = ""
                else:
                    current_seq += line
            if current_seq:
                sequences.append({"sequence": current_seq, "id": current_id})
    elif file_path.endswith(".json"):
        with open(file_path) as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                seq = item.get("sequence", "").strip()
                sid = item.get("id", item.get("name", ""))
                if seq:
                    sequences.append({"sequence": seq, "id": str(sid)})
    else:
        with open(file_path) as f:
            for i, line in enumerate(f):
                seq = line.strip()
                if seq and not seq.startswith("#"):
                    sequences.append({"sequence": seq, "id": f"ext_{i}"})
    return sequences


def motif_similarity(window, reference_seqs, k=3):
    ref_kmers = set()
    for ref in reference_seqs:
        for i in range(len(ref) - k + 1):
            ref_kmers.add(ref[i : i + k])

    if not ref_kmers:
        return 0.0

    window_kmers = []
    for i in range(len(window) - k + 1):
        window_kmers.append(window[i : i + k])

    if not window_kmers:
        return 0.0

    hits = sum(1 for km in window_kmers if km in ref_kmers)
    return hits / len(window_kmers)


def load_external_templates(
    file_path, reference_templates, target_len=20, min_len=12, max_len=30, n=20, min_charge=1
):
    sequences = _read_sequences_from_file(file_path)
    print(f"  Loaded {len(sequences)} sequences from {file_path}")

    ref_seqs = [t["sequence"] for t in reference_templates] if reference_templates else []
    print(f"  Reference AMP pool: {len(ref_seqs)} sequences for motif comparison")

    processed = []
    for item in sequences:
        seq = item["sequence"].upper()
        if not all(c in AA_SET for c in seq):
            clean = "".join(c for c in seq if c in AA_SET)
            if len(clean) < min_len:
                continue
            seq = clean

        best_window = None
        best_combined = -1
        best_motif_sim = 0
        best_props = None

        for wlen in range(min_len, min(max_len + 1, len(seq) + 1)):
            for start in range(len(seq) - wlen + 1):
                window = seq[start : start + wlen]
                if "C" in window:
                    continue

                props = compute_properties(window)
                if props is None or props["net_charge"] < min_charge:
                    continue

                physchem_score, _ = score_window(window)
                msim = motif_similarity(window, ref_seqs, k=3) if ref_seqs else 0.5
                combined = msim * 5.0 + physchem_score * 1.0

                if combined > best_combined:
                    best_combined = combined
                    best_window = window
                    best_motif_sim = msim
                    best_props = props

        if best_window is None:
            continue

        processed.append(
            {
                "sequence": best_window,
                "mic": 999,
                "specificity": 50.0,
                "match_level": "external",
                "n_other_species": 0,
                "source_id": item["id"],
                "original_sequence": item["sequence"],
                "original_length": len(item["sequence"]),
                "motif_similarity": best_motif_sim,
                "combined_score": best_combined,
                "template_score": min(1.0, best_combined / 10.0),
                "props": best_props,
            }
        )

    processed.sort(key=lambda x: x["combined_score"], reverse=True)
    seen = set()
    unique = []
    for p in processed:
        if p["sequence"] not in seen:
            seen.add(p["sequence"])
            unique.append(p)

    selected = unique[:n]
    print(
        f"  Selected {len(selected)} external templates "
        f"(from {len(sequences)} input sequences)"
    )
    if selected:
        lens = [len(s["sequence"]) for s in selected]
        sims = [s["motif_similarity"] for s in selected]
        print(f"    Window lengths: {min(lens)}-{max(lens)} " f"(mean {np.mean(lens):.0f})")
        print(
            f"    Motif similarity to known AMPs: " f"{np.mean(sims):.3f} ± {np.std(sims):.3f}"
        )
        uHs = [compute_hydrophobic_moment(s["sequence"]) for s in selected]
        print(f"    Mean uH: {np.mean(uHs):.3f}")
    return selected


def score_candidate(seq, props, identity=None):
    if props is None:
        return 0.0, {}

    scores = {}

    charge = props["net_charge"]
    if 3 <= charge <= 6:
        scores["charge"] = 1.0
    elif 2 <= charge <= 8:
        scores["charge"] = 0.7
    elif 1 <= charge <= 10:
        scores["charge"] = 0.3
    else:
        scores["charge"] = 0.0

    scores["uH"] = min(1.0, props["hydrophobic_moment"] / 0.5)

    hf = props["frac_hydrophobic"]
    if 0.35 <= hf <= 0.55:
        scores["hydrophobic"] = 1.0
    elif 0.25 <= hf <= 0.65:
        scores["hydrophobic"] = 0.6
    else:
        scores["hydrophobic"] = 0.2

    scores["amphipathic"] = helix_amphipathic_score(seq)

    L = len(seq)
    if 15 <= L <= 30:
        scores["length"] = 1.0
    elif 10 <= L <= 40:
        scores["length"] = 0.7
    else:
        scores["length"] = 0.3

    if identity is not None:
        if identity < 0.5:
            scores["novelty"] = 1.0
        elif identity < 0.7:
            scores["novelty"] = 0.8
        elif identity < 0.85:
            scores["novelty"] = 0.6
        elif identity < 0.95:
            scores["novelty"] = 0.4
        else:
            scores["novelty"] = 0.1

    weights = {
        "charge": 2.0,
        "uH": 2.0,
        "hydrophobic": 1.5,
        "amphipathic": 1.0,
        "length": 0.5,
        "novelty": 1.5,
    }
    total_w = sum(weights.get(k, 1.0) for k in scores)
    total_s = sum(scores[k] * weights.get(k, 1.0) for k in scores)
    return total_s / total_w, scores


def run_generation(
    model,
    seq_tok,
    device,
    templates,
    tok_to_aa,
    aa_to_tok,
    mask_strategy="random",
    mask_ratio=0.5,
    kmer_k=3,
    n_variants=20,
    n_refine_steps=5,
    temperature=0.8,
    top_k=20,
    refine_rounds=3,
    verbose=True,
    use_planner=False,
    history=None,
):

    if history is None:
        history = _new_history()
    candidates = []
    t0 = time.time()

    _PL = sys.modules[__name__]
    _score = make_score_fn(_PL)
    _regen = make_regenerate_fn(
        _PL,
        model,
        seq_tok,
        device,
        tok_to_aa,
        aa_to_tok,
        n_refine_steps=3,
        temperature=temperature * 0.9,
        top_k=top_k,
    )
    _resample = make_resample_fn(
        _PL,
        model,
        seq_tok,
        device,
        tok_to_aa,
        aa_to_tok,
        mask_ratio=0.3,
        n_refine_steps=3,
        temperature=temperature * 0.9,
        top_k=top_k,
    )
    _mode = _AGENT_CFG.get("mode", "agent")
    _agent_infos = []

    for ti, tpl in enumerate(templates):
        tpl_props = tpl.get("props") or compute_properties(tpl["sequence"])

        if use_planner:
            cur_mask_ratio, plan_reason = plan_mask_ratio(
                tpl_props, history, default=mask_ratio
            )
        else:
            cur_mask_ratio, plan_reason = mask_ratio, "fixed"

        if verbose and ti < 3:
            print(f"    [planner] tpl {ti+1}: ratio={cur_mask_ratio} " f"({plan_reason})")

        for vi in range(n_variants):
            gen_tokens = generate_template_variant(
                model,
                seq_tok,
                device,
                tpl["sequence"],
                tok_to_aa,
                aa_to_tok,
                mask_ratio=cur_mask_ratio,
                mask_strategy=mask_strategy,
                kmer_k=kmer_k,
                n_refine_steps=n_refine_steps,
                temperature=temperature,
                top_k=top_k,
            )

            var = tokens_to_seq(gen_tokens, tok_to_aa)
            if len(var) < 5:
                continue

            n_ref, improved = 0, False
            score_before = score_after = None
            agent_info = None
            if refine_rounds > 0 and _mode != "none":
                var, agent_info = refine_one(
                    var,
                    _mode,
                    _regen,
                    _resample,
                    _score,
                    max_rounds=refine_rounds,
                    min_improvement=0.02,
                    patience=1,
                    max_ratio=0.3,
                )
                n_ref = agent_info["rounds_accepted"]
                improved = agent_info["improved"]
                score_before = agent_info["initial_score"]
                score_after = agent_info["final_score"]
                _agent_infos.append(agent_info)
                _record_history(
                    history,
                    tpl["sequence"],
                    tpl_props,
                    {
                        "mask_ratio": cur_mask_ratio,
                        "rounds": n_ref,
                        "improved": improved,
                        "score_before": score_before,
                        "score_after": score_after,
                    },
                )
            if len(var) < 5:
                continue

            ml = min(len(tpl["sequence"]), len(var))
            mx = max(len(tpl["sequence"]), len(var))
            ident = sum(a == b for a, b in zip(tpl["sequence"][:ml], var[:ml])) / max(mx, 1)

            candidates.append(
                {
                    "sequence": var,
                    "template": tpl["sequence"],
                    "template_id": tpl.get("source_id", ""),
                    "template_mic": tpl["mic"],
                    "identity": ident,
                    "mask_ratio": cur_mask_ratio,
                    "plan_reason": plan_reason,
                    "mask_strategy": mask_strategy,
                    "kmer_k": kmer_k if mask_strategy == "kmer" else None,
                    "refine_rounds": refine_rounds,
                    "refine_rounds_applied": n_ref,
                    "refine_improved": improved,
                    "score_before_refine": score_before,
                    "score_after_refine": score_after,
                    "refine_mode": _mode,
                    "agent": agent_info,
                }
            )

        if verbose and (ti + 1) % 10 == 0:
            print(
                f"    {ti+1}/{len(templates)}: {len(candidates)} variants "
                f"({time.time()-t0:.0f}s)"
            )

    if _agent_infos:
        history["agent_summary"] = _agent_summarize(_agent_infos)
        history["agent_summary"]["refine_mode"] = _mode
        if verbose:
            _agent_print(history["agent_summary"], f"refine_mode={_mode}")

    if verbose:
        print(f"  Generated {len(candidates)} variants ({time.time()-t0:.0f}s)")
        if use_planner and candidates:
            dist = Counter(c["mask_ratio"] for c in candidates)
            print(f"  [planner] mask_ratio distribution: {dict(dist)}")

    return candidates, history


def evaluate_candidates(candidates):
    seen = set()
    unique = []
    for c in candidates:
        if c["sequence"] not in seen:
            seen.add(c["sequence"])
            unique.append(c)

    valid = []
    for c in unique:
        props = compute_properties(c["sequence"])
        if props is None:
            continue
        c["properties"] = props
        score, sub = score_candidate(c["sequence"], props, identity=c.get("identity"))
        c["score"] = score
        c["sub_scores"] = sub
        valid.append(c)

    if not valid:
        return valid, {}

    scores = [c["score"] for c in valid]
    identities = [c["identity"] for c in valid]
    charges = [c["properties"]["net_charge"] for c in valid]
    uHs = [c["properties"]["hydrophobic_moment"] for c in valid]
    hydro_fracs = [c["properties"]["frac_hydrophobic"] for c in valid]

    all_aa = Counter()
    for c in valid:
        all_aa.update(c["sequence"])
    n_unique_aa = len(all_aa)

    n_sample = min(100, len(valid))
    sample = random.sample(valid, n_sample) if len(valid) > n_sample else valid
    pairwise_ids = []
    for i in range(len(sample)):
        for j in range(i + 1, len(sample)):
            s1, s2 = sample[i]["sequence"], sample[j]["sequence"]
            ml = min(len(s1), len(s2))
            mx = max(len(s1), len(s2))
            pid = sum(a == b for a, b in zip(s1[:ml], s2[:ml])) / max(mx, 1) if mx > 0 else 0
            pairwise_ids.append(pid)
    mean_pairwise_id = float(np.mean(pairwise_ids)) if pairwise_ids else 0.0

    summary = {
        "n_total": len(candidates),
        "n_unique": len(unique),
        "n_valid": len(valid),
        "n_unique_aa": n_unique_aa,
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "median_score": float(np.median(scores)),
        "mean_identity": float(np.mean(identities)),
        "std_identity": float(np.std(identities)),
        "mean_charge": float(np.mean(charges)),
        "mean_uH": float(np.mean(uHs)),
        "mean_hydro_frac": float(np.mean(hydro_fracs)),
        "mean_pairwise_identity": mean_pairwise_id,
        "all_scores": scores,
        "all_identities": identities,
        "all_charges": charges,
        "all_uHs": uHs,
        "all_hydro_fracs": hydro_fracs,
    }

    return valid, summary


def run_ablation(model, seq_tok, device, templates, tok_to_aa, aa_to_tok, args):
    strategies = [
        {"name": "random", "mask_strategy": "random", "kmer_k": 3},
        {"name": "kmer_k3", "mask_strategy": "kmer", "kmer_k": 3},
        {"name": "kmer_k5", "mask_strategy": "kmer", "kmer_k": 5},
    ]
    mask_ratios = [0.3, 0.5, 0.7]
    refine_options = [
        {"name": "no_refine", "rounds": 0},
        {"name": "refine_3", "rounds": 3},
    ]

    all_results = []
    total_configs = len(strategies) * len(mask_ratios) * len(refine_options)
    config_idx = 0

    for strat in strategies:
        for mr in mask_ratios:
            for ref in refine_options:
                config_idx += 1
                config_name = f"{strat['name']}_mr{mr}_{'ref' if ref['rounds']>0 else 'noref'}"

                print(f"\n{'─'*50}")
                print(f"  [{config_idx}/{total_configs}] {config_name}")
                print(
                    f"    strategy={strat['name']}, mask_ratio={mr}, "
                    f"refine={ref['rounds']} rounds"
                )
                print(f"{'─'*50}")

                random.seed(args.seed)
                torch.manual_seed(args.seed)

                candidates, _ = run_generation(
                    model,
                    seq_tok,
                    device,
                    templates,
                    tok_to_aa,
                    aa_to_tok,
                    mask_strategy=strat["mask_strategy"],
                    mask_ratio=mr,
                    kmer_k=strat["kmer_k"],
                    n_variants=args.n_variants_ablation,
                    n_refine_steps=args.n_refine_steps,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    refine_rounds=ref["rounds"],
                    verbose=True,
                    use_planner=False,
                    history=None,
                )

                valid, summary = evaluate_candidates(candidates)

                result = {
                    "config_name": config_name,
                    "mask_strategy": strat["name"],
                    "mask_ratio": mr,
                    "kmer_k": strat["kmer_k"],
                    "refine_rounds": ref["rounds"],
                    **{k: v for k, v in summary.items() if not k.startswith("all_")},
                }
                all_results.append(result)

                detail_path = os.path.join(args.output_dir, f"ablation_{config_name}.json")
                detail_data = {
                    "config": result,
                    "summary": {k: v for k, v in summary.items() if not k.startswith("all_")},
                    "distributions": {k: v for k, v in summary.items() if k.startswith("all_")},
                    "candidates": [
                        {
                            "sequence": c["sequence"],
                            "identity": c["identity"],
                            "score": c["score"],
                            "properties": c["properties"],
                        }
                        for c in valid[:200]
                    ],
                }
                with open(detail_path, "w") as f:
                    json.dump(detail_data, f, indent=2, ensure_ascii=False)

                print(
                    f"    → score={summary.get('mean_score', 0):.3f}±"
                    f"{summary.get('std_score', 0):.3f}, "
                    f"identity={summary.get('mean_identity', 0):.3f}, "
                    f"unique_aa={summary.get('n_unique_aa', 0)}/20, "
                    f"pairwise_id={summary.get('mean_pairwise_identity', 0):.3f}"
                )

    print(f"\n{'='*80}")
    print(f" 消融实验结果汇总")
    print(f"{'='*80}")
    print(
        f"  {'Config':<35} {'Score':>12} {'Identity':>10} "
        f"{'Charge':>8} {'uH':>8} {'AA':>5} {'PairID':>8}"
    )
    print(f"  {'─'*90}")
    for r in all_results:
        print(
            f"  {r['config_name']:<35} "
            f"{r.get('mean_score',0):.3f}±{r.get('std_score',0):.3f}  "
            f"{r.get('mean_identity',0):>8.3f}  "
            f"{r.get('mean_charge',0):>7.1f} "
            f"{r.get('mean_uH',0):>7.3f} "
            f"{r.get('n_unique_aa',0):>4}/20 "
            f"{r.get('mean_pairwise_identity',0):>7.3f}"
        )

    summary_path = os.path.join(args.output_dir, "ablation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n  汇总已保存: {summary_path}")

    return all_results


TOOLS = {
    "retrieve_templates": retrieve_templates,
    "compute_specificity": compute_specificity,
    "extract_best_window": extract_best_window,
    "load_external_templates": load_external_templates,
    "generate_masked": generate_template_variant,
    "confidence_iterative_generate": confidence_iterative_generate,
    "diagnose_structure": diagnose_positions,
    "repair": iterative_refine,
    "score_candidate": score_candidate,
    "compute_properties": compute_properties,
    "plan_mask_ratio": plan_mask_ratio,
}

TOOL_SPECS = {
    "retrieve_templates": {
        "input": "amp_data_path, target_species, n, max_mic",
        "output": "list of templates with specificity scores",
        "desc": "strain-species-genus hierarchical retrieval with specificity scoring",
    },
    "compute_specificity": {
        "input": "activities, target triple, max_mic",
        "output": "(target_mic, specificity, match_level, n_other)",
        "desc": "specificity = MIC_others / MIC_target",
    },
    "generate_masked": {
        "input": "template_seq, mask_ratio, mask_strategy, temperature, top_k",
        "output": "token tensor of generated variant",
        "desc": "masked infilling with confidence-based iterative refinement",
    },
    "diagnose_structure": {
        "input": "sequence",
        "output": "per-position defect score array",
        "desc": "five defect types: hydrophobic run>4, hydrophilic run>5, "
        "charge clustering, amphipathicity violation, missing terminal cation",
    },
    "repair": {
        "input": "tokens, max_rounds, min_improvement",
        "output": "(best_tokens, rounds_applied, improved, score_before, score_after)",
        "desc": "diagnose-remask-regenerate-accept reflection loop",
    },
    "score_candidate": {
        "input": "sequence, properties, identity",
        "output": "(score, sub_scores)",
        "desc": "composite score over charge, uH, hydrophobicity, "
        "amphipathicity, length, novelty",
    },
    "plan_mask_ratio": {
        "input": "template_props, history, default",
        "output": "(mask_ratio, reason)",
        "desc": "planner selects mask ratio per template from "
        "physicochemical properties and repair history",
    },
}


def main():
    p = argparse.ArgumentParser(description="OrderAMP (Joint Training + Agent)")
    p.add_argument(
        "--mode",
        type=str,
        default="species",
        choices=["species", "motif", "ablation", "species_benchmark"],
        help="species=从目标菌种模板生成, motif=从外部短肽提取motif生成, ablation=消融实验",
    )
    p.add_argument("--ft_ckpt", type=str, required=True, help="LoRA checkpoint 路径")
    p.add_argument("--esm3_model", type=str, default="esm3_sm_open_v1")
    p.add_argument("--amp_data", type=str, default=None, help="AMP 数据 JSON (species 模式必需)")
    p.add_argument("--target_species", type=str, default=None, help="目标菌种 (species 模式必需)")
    p.add_argument("--n_templates", type=int, default=30)
    p.add_argument("--n_variants", type=int, default=20, help="正式生成: 每个模板的变体数")
    p.add_argument("--n_variants_ablation", type=int, default=10, help="消融实验: 每个配置每个模板的变体数")
    p.add_argument("--max_mic", type=float, default=32)
    p.add_argument("--n_refine_steps", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--n_output", type=int, default=30)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument(
        "--mask_strategy",
        type=str,
        default="random",
        choices=["random", "kmer"],
        help="masking 策略 (消融最优: random)",
    )
    p.add_argument(
        "--mask_ratio",
        type=float,
        default=0.5,
        help="mask 比例 (消融最优: 0.5); --use_planner 时作为默认值",
    )
    p.add_argument("--kmer_k", type=int, default=3, help="K-mer mask 的 k 值")
    p.add_argument("--refine_rounds", type=int, default=3, help="迭代修复轮数 (消融最优: 3, 0=关闭)")
    p.add_argument(
        "--refine_mode",
        type=str,
        default="agent",
        choices=["agent", "broad", "bestofn", "none"],
        help="agent=按主导缺陷定向修复; broad=无差别重掩" "(原行为); bestofn=同预算盲重采样对照; " "none=不修复",
    )
    p.add_argument(
        "--use_planner",
        action="store_true",
        help="启用 per-template planner 动态选择 mask_ratio；" "关闭则所有模板固定为 --mask_ratio",
    )
    p.add_argument(
        "--external_templates", type=str, default=None, help="外部短肽数据库 (FASTA/JSON/txt)"
    )
    p.add_argument("--ext_target_len", type=int, default=20)
    p.add_argument("--ext_min_len", type=int, default=12)
    p.add_argument("--ext_max_len", type=int, default=30)
    p.add_argument("--n_ext_templates", type=int, default=20)
    p.add_argument("--seed_candidates", type=str, default=None, help="已有的候选序列 JSON, 加入筛选池")
    p.add_argument("--use_vanilla", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--mic_head",
        default=None,
        help="unit-corrected stable-input three-species head checkpoint",
    )
    p.add_argument(
        "--mic_guard",
        action="store_true",
        help="Reject physical-score improvements that worsen predicted target activity or selectivity",
    )
    p.add_argument("--mic_tolerance_log10", type=float, default=0.0)
    p.add_argument("--max_template_len", type=int, default=50)
    p.add_argument(
        "--species_tool_dir", default=None, help="Directory containing species_benchmark.py"
    )
    args = p.parse_args()
    if args.mic_head or args.mode == "species_benchmark":
        from pathlib import Path

        tool_dir = (
            Path(args.species_tool_dir)
            if args.species_tool_dir
            else Path(__file__).resolve().parent / "."
        )
        if (
            not tool_dir.exists()
            and (Path(__file__).resolve().parent / "species_benchmark.py").exists()
        ):
            tool_dir = Path(__file__).resolve().parent
        sys.path.insert(0, str(tool_dir))

        import sysconfig, importlib

        sys.path.insert(0, sysconfig.get_paths()["purelib"])
        importlib.import_module("esm")
        sys.path.pop(0)
        import species_benchmark as species

        if args.mode == "species_benchmark":
            species.run_seed(args.seed)
        elif args.mode == "species":
            species.run_single_pipeline(args, sys.modules[__name__])
        else:
            p.error("--mic_head is supported in species mode")
        return
    _AGENT_CFG["mode"] = args.refine_mode

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode in ("species", "ablation"):
        if not args.amp_data or not args.target_species:
            p.error(f"--mode {args.mode} 需要 --amp_data 和 --target_species")
    if args.mode == "motif":
        if not args.external_templates:
            p.error("--mode motif 需要 --external_templates")

    if args.output_dir is None:
        tag = args.target_species or "motif"
        suffix = {"species": "", "motif": "_motif", "ablation": "_ablation"}[args.mode]
        args.output_dir = f"outputs/design/{tag}{suffix}"
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 65)
    print(f" OrderAMP (agent) — mode: {args.mode}")
    print(f" Optimal config: random mask, ratio=0.5, refine=3 rounds")
    print(f" Planner: {'ON (per-template)' if args.use_planner else 'OFF (fixed ratio)'}")
    print(" Training objective: see the supplied checkpoint training configuration")
    if args.mode == "species":
        print(f" Target: {args.target_species}")
        print(f" Templates: {args.n_templates} species-specific x {args.n_variants} variants")
    elif args.mode == "motif":
        print(f" External templates: {args.external_templates}")
        if args.target_species:
            print(f" Reference species: {args.target_species}")
        print(f" Motif-guided window extraction → {args.n_ext_templates} templates")
    else:
        print(f" Target: {args.target_species}")
        print(f" Ablation: 3 strategies x 3 ratios x 2 refine = 18 configs")
    print(f" Decoding: temperature={args.temperature}, top_k={args.top_k}")
    print("=" * 65)

    from esm.models.esm3 import ESM3
    from peft import PeftModel

    base = ESM3.from_pretrained(args.esm3_model, device=torch.device("cpu")).float()
    if args.use_vanilla:
        print("  *** VANILLA MODE ***")
        model = base.to(device)
    else:
        print(f"  加载 LoRA: {args.ft_ckpt}")
        model = PeftModel.from_pretrained(base, args.ft_ckpt)
        model = model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    seq_tok = base.tokenizers.sequence
    tok_to_aa, aa_to_tok = build_token_aa_maps(seq_tok)

    templates = []
    ref_templates = []

    if args.mode in ("species", "ablation"):
        print(f"\n[Step 1] Retrieving species-specific templates...")
        templates = retrieve_templates(
            args.amp_data, args.target_species, args.n_templates, args.max_mic
        )
        ref_templates = list(templates)

        if args.external_templates and os.path.exists(args.external_templates):
            print(f"\n[Step 1b] Loading external templates (motif-guided)...")
            ext_templates = load_external_templates(
                args.external_templates,
                reference_templates=ref_templates,
                target_len=args.ext_target_len,
                min_len=args.ext_min_len,
                max_len=args.ext_max_len,
                n=args.n_ext_templates,
            )
            print(
                f"  Merging: {len(templates)} species-specific + "
                f"{len(ext_templates)} external = "
                f"{len(templates) + len(ext_templates)} total"
            )
            templates = templates + ext_templates

    elif args.mode == "motif":
        if args.amp_data and args.target_species:
            print(f"\n[Step 1a] Loading reference AMPs for motif comparison...")
            ref_templates = retrieve_templates(
                args.amp_data, args.target_species, args.n_templates, args.max_mic
            )
            print(f"  Reference pool: {len(ref_templates)} AMPs")
        else:
            print(f"\n[Step 1a] No reference AMPs — using physicochemical scoring only")

        print(f"\n[Step 1b] Extracting motif-guided templates from external database...")
        templates = load_external_templates(
            args.external_templates,
            reference_templates=ref_templates,
            target_len=args.ext_target_len,
            min_len=args.ext_min_len,
            max_len=args.ext_max_len,
            n=args.n_ext_templates,
        )

    if not templates:
        print("  No templates found!")
        return

    if args.mode == "ablation":
        run_ablation(model, seq_tok, device, templates, tok_to_aa, aa_to_tok, args)
        return

    print(f"\n[Step 2] Generating variants...")
    candidates, gen_history = run_generation(
        model,
        seq_tok,
        device,
        templates,
        tok_to_aa,
        aa_to_tok,
        mask_strategy=args.mask_strategy,
        mask_ratio=args.mask_ratio,
        kmer_k=args.kmer_k,
        n_variants=args.n_variants,
        n_refine_steps=args.n_refine_steps,
        temperature=args.temperature,
        top_k=args.top_k,
        refine_rounds=args.refine_rounds,
        use_planner=args.use_planner,
        history=None,
    )

    all_aa = Counter()
    for c in candidates:
        all_aa.update(c["sequence"])
    total_aa = sum(all_aa.values())
    if total_aa > 0:
        print(f"\n  [Diagnostic] AA composition:")
        sorted_aa = sorted(all_aa.items(), key=lambda x: -x[1])
        line1 = "    "
        line2 = "    "
        for aa, cnt in sorted_aa:
            line1 += f"{aa:>5}"
            line2 += f"{cnt/total_aa:>4.0%} "
        print(line1)
        print(line2)
        n_unique_aa = len(all_aa)
        print(
            f"    Unique AA: {n_unique_aa}/20 "
            f"{'*** MODE COLLAPSE ***' if n_unique_aa < 10 else '(OK)'}"
        )

    print(f"\n[Step 3] Scoring...")
    valid, summary = evaluate_candidates(candidates)
    print(
        f"  Valid: {summary.get('n_valid', 0)}, "
        f"Score: {summary.get('mean_score', 0):.3f}±{summary.get('std_score', 0):.3f}"
    )

    all_file = os.path.join(args.output_dir, "all_candidates.json")
    all_data = []
    for c in valid:
        all_data.append(
            {
                "sequence": c["sequence"],
                "template": c.get("template", ""),
                "template_id": c.get("template_id", ""),
                "template_mic": c.get("template_mic"),
                "identity": round(c.get("identity", 0), 3),
                "mask_ratio": c.get("mask_ratio", 0.5),
                "mask_strategy": c.get("mask_strategy", "random"),
                "plan_reason": c.get("plan_reason", ""),
                "refine_rounds_applied": c.get("refine_rounds_applied", 0),
                "refine_improved": c.get("refine_improved", False),
                "score_before_refine": c.get("score_before_refine"),
                "score_after_refine": c.get("score_after_refine"),
                "score": round(c["score"], 4),
                "sub_scores": {k: round(v, 3) for k, v in c.get("sub_scores", {}).items()},
                **{
                    k: round(v, 4) if isinstance(v, float) else v
                    for k, v in c["properties"].items()
                },
            }
        )
    with open(all_file, "w") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)
    print(f"  All candidates saved: {all_file} ({len(all_data)} seqs)")

    history_path = os.path.join(args.output_dir, "agent_history.json")
    hist_summary = {
        "planner_enabled": args.use_planner,
        "mask_ratio_distribution": dict(Counter(c["mask_ratio"] for c in candidates)),
        "repair_success_by_uh": gen_history["repair_success_by_uh"],
        "n_templates_seen": len(gen_history["per_template"]),
    }
    with open(history_path, "w") as f:
        json.dump(hist_summary, f, indent=2, ensure_ascii=False)
    print(f"  Agent history saved: {history_path}")

    if args.seed_candidates and os.path.exists(args.seed_candidates):
        with open(args.seed_candidates) as f:
            seeds = json.load(f)
        n_seeds = 0
        for s in seeds:
            seq = s.get("sequence", "").strip()
            if not seq or not all(c in AA_SET for c in seq):
                continue
            props = compute_properties(seq)
            if props is None:
                continue
            score, sub = score_candidate(seq, props)
            seed_entry = {
                "sequence": seq,
                "template": s.get("template", "seed"),
                "template_id": s.get("template_id", "seed"),
                "template_mic": s.get("template_mic"),
                "identity": s.get("identity", 0),
                "mask_ratio": s.get("mask_ratio", 0),
                "mask_strategy": "seed",
                "properties": props,
                "score": score,
                "sub_scores": sub,
                "source": "seed",
            }
            valid.append(seed_entry)
            n_seeds += 1
        print(f"  Added {n_seeds} seed candidates from {args.seed_candidates}")

    print(f"\n[Step 4] Diversity selection (top {args.n_output})...")
    valid.sort(key=lambda x: x["score"], reverse=True)

    n_pool = min(len(valid), max(args.n_output * 3, 100))
    pool = valid[:n_pool]

    if len(pool) > args.n_output:
        embs = extract_embeddings(model, seq_tok, [c["sequence"] for c in pool], device)
        sim = embs @ embs.T
        selected_idx = [0]
        while len(selected_idx) < args.n_output and len(selected_idx) < len(pool):
            best_idx, best_div = -1, -float("inf")
            for i in range(len(pool)):
                if i in selected_idx:
                    continue
                max_sim = max(sim[i, j] for j in selected_idx)
                div = pool[i]["score"] * (1 - max_sim * 0.5)
                if div > best_div:
                    best_div = div
                    best_idx = i
            if best_idx >= 0:
                selected_idx.append(best_idx)
            else:
                break
        final = [pool[i] for i in selected_idx]
    else:
        final = pool

    target_label = args.target_species or "motif-guided generation"
    print(f"\n{'='*65}")
    print(f" Top {len(final)} candidates for {target_label}")
    print(f"{'='*65}")
    print(
        f"\n  {'#':>3} {'序列':<40} {'来源':>6} {'charge':>7} {'uH':>6} "
        f"{'hydro%':>7} {'ident':>6} {'score':>6}"
    )
    print(f"  {'─'*88}")

    for i, c in enumerate(final):
        pr = c["properties"]
        seq_disp = c["sequence"][:37] + "..." if len(c["sequence"]) > 37 else c["sequence"]
        src = c.get("source", c.get("mask_strategy", "gen"))[:6]
        print(
            f"  {i+1:3d} {seq_disp:<40} {src:>6} {pr['net_charge']:>+6.1f} "
            f"{pr['hydrophobic_moment']:>6.3f} {pr['frac_hydrophobic']:>6.0%} "
            f"{c.get('identity', 0):>5.2f} {c['score']:>6.3f}"
        )

    save_data = []
    for i, c in enumerate(final):
        save_data.append(
            {
                "rank": i + 1,
                "sequence": c["sequence"],
                "source": c.get("source", c.get("mask_strategy", "generated")),
                "template": c.get("template", ""),
                "template_id": c.get("template_id", ""),
                "template_mic": c.get("template_mic"),
                "identity": round(c.get("identity", 0), 3),
                "mask_ratio": c.get("mask_ratio", 0),
                "mask_strategy": c.get("mask_strategy", ""),
                "plan_reason": c.get("plan_reason", ""),
                "refine_rounds_applied": c.get("refine_rounds_applied", 0),
                "refine_improved": c.get("refine_improved", False),
                "score_before_refine": c.get("score_before_refine"),
                "score_after_refine": c.get("score_after_refine"),
                "score": round(c["score"], 4),
                "sub_scores": {k: round(v, 3) for k, v in c.get("sub_scores", {}).items()},
                **{
                    k: round(v, 4) if isinstance(v, float) else v
                    for k, v in c["properties"].items()
                },
            }
        )

    out_file = os.path.join(args.output_dir, "candidates.json")
    with open(out_file, "w") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {out_file}")

    fasta_file = os.path.join(args.output_dir, "candidates.fasta")
    with open(fasta_file, "w") as f:
        for d in save_data:
            f.write(
                f">rank{d['rank']} score={d['score']} "
                f"charge={d['net_charge']:+.0f} "
                f"uH={d['hydrophobic_moment']:.3f} "
                f"src={d.get('source','gen')}\n"
            )
            f.write(f"{d['sequence']}\n")
    print(f"  FASTA (top): {fasta_file}")

    all_fasta = os.path.join(args.output_dir, "all_candidates.fasta")
    with open(all_fasta, "w") as f:
        for j, d in enumerate(all_data):
            f.write(
                f">gen{j+1} score={d['score']} "
                f"charge={d['net_charge']:+.0f} "
                f"uH={d['hydrophobic_moment']:.3f}\n"
            )
            f.write(f"{d['sequence']}\n")
    print(f"  FASTA (all): {all_fasta}")

    if final:
        scores_val = [c["score"] for c in final]
        print(f"\n  Score: {np.mean(scores_val):.3f} ± {np.std(scores_val):.3f}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
