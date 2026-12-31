import json, math, random, time, hashlib
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np, torch
from mic_multitask import MultiTaskModel
from mic_units import SPECIES
from repair_core import diagnose_defects, total_defect, choose_action, defect_profile


def extract_stable_embeddings(seqs, encoder, tok, batch_size=32):

    device = next(encoder.parameters()).device
    groups = defaultdict(list)
    out = [None] * len(seqs)
    for i, s in enumerate(seqs):
        groups[len(s)].append(i)
    with torch.no_grad():
        for L, indices in sorted(groups.items()):
            for b in range(0, len(indices), batch_size):
                ii = indices[b : b + batch_size]
                ids = torch.tensor(
                    [tok.encode(seqs[i]) for i in ii], dtype=torch.long, device=device
                )
                emb = encoder(sequence_tokens=ids).embeddings[:, 1 : L + 1].mean(1).cpu()
                for i, e in zip(ii, emb):
                    out[i] = e
    return torch.stack(out)


class SpeciesPredictor:
    def __init__(
        self, checkpoint, encoder, tokenizer, target="Escherichia coli", batch_size=32
    ):
        self.ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if self.ck["units"] != "uM":
            raise ValueError("Predictor must use normalized uM targets")
        if target not in self.ck["species"]:
            raise ValueError("Target not supported by three-species head")
        self.target = self.ck["species"].index(target)
        self.encoder = encoder
        self.tok = tokenizer
        self.device = next(encoder.parameters()).device
        self.batch_size = batch_size
        self.cache = {}
        self.batch_calls = 0
        self.sequence_encodings = 0
        self.head = (
            MultiTaskModel(self.ck["input_dim"], self.ck["hidden_dim"], self.ck["dropout"])
            .to(self.device)
            .eval()
        )
        self.head.load_state_dict(self.ck["state_dict"])
        self.mu = self.ck["mean"].to(self.device)
        self.sd = self.ck["std"].to(self.device)
        for p in self.head.parameters():
            p.requires_grad = False

    def predict(self, seqs):
        pending = list(dict.fromkeys(s for s in seqs if s not in self.cache))
        groups = defaultdict(list)
        for s in pending:
            groups[len(s)].append(s)
        batches = [
            ss[b : b + self.batch_size]
            for L, ss in sorted(groups.items())
            for b in range(0, len(ss), self.batch_size)
        ]
        with torch.no_grad():
            for batch in batches:
                ids = torch.tensor(
                    [self.tok.encode(s) for s in batch], dtype=torch.long, device=self.device
                )
                out = self.encoder(sequence_tokens=ids).embeddings
                feat = torch.stack(
                    [out[i, 1 : len(s) + 1].mean(0) for i, s in enumerate(batch)]
                )
                pred, logits = self.head((feat - self.mu) / self.sd)
                probs = logits.softmax(-1)
                self.batch_calls += 1
                self.sequence_encodings += len(batch)
                for s, reg, prob in zip(batch, pred.cpu().tolist(), probs.cpu().tolist()):
                    others = [reg[i] for i in range(3) if i != self.target]
                    self.cache[s] = dict(
                        logmic_ecoli=reg[0],
                        logmic_saureus=reg[1],
                        logmic_bsubtilis=reg[2],
                        target_logmic=reg[self.target],
                        log_specificity=sum(others) / 2 - reg[self.target],
                        min_log_specificity=min(others) - reg[self.target],
                        predicted_class=int(np.argmax(prob)),
                        target_class_probability=prob[self.target],
                        class_probability_ecoli=prob[0],
                        class_probability_saureus=prob[1],
                        class_probability_bsubtilis=prob[2],
                    )
        return [self.cache[s] for s in seqs]


def guarded_accept(before, after, tolerance=0.0):
    deltas = {
        "target_delta": after["target_logmic"] - before["target_logmic"],
        "specificity_delta": after["log_specificity"] - before["log_specificity"],
        "min_specificity_delta": after["min_log_specificity"] - before["min_log_specificity"],
    }
    ok = (
        deltas["target_delta"] <= tolerance + 1e-7
        and deltas["specificity_delta"] >= -tolerance - 1e-7
        and deltas["min_specificity_delta"] >= -tolerance - 1e-7
    )
    return bool(ok), deltas


class RepairEngine:
    def __init__(self, pl, model, tok):
        self.pl = pl
        self.model = model
        self.tok = tok
        self.device = next(model.parameters()).device
        self.toaa, self.totok = pl.build_token_aa_maps(tok)
        self.aa = sorted(self.totok)
        self.ids = torch.tensor([self.totok[a] for a in self.aa], device=self.device)
        self.batch_calls = 0
        self.sequence_forward_equivalents = 0

    def reset(self):
        self.batch_calls = 0
        self.sequence_forward_equivalents = 0

    def score(self, seq):
        return float(self.pl.score_candidate(seq, self.pl.compute_properties(seq))[0])

    def regenerate(self, seqs, positions, steps=3, temperature=0.72, seed=42, top_k=20):

        torch.manual_seed(seed)
        outseq = list(seqs)
        grouped = defaultdict(list)
        for i, (s, pos) in enumerate(zip(seqs, positions)):
            if pos:
                grouped[len(s), len(pos)].append(i)
        with torch.no_grad():
            for (L, nmask), indices in sorted(grouped.items()):
                for b in range(0, len(indices), 16):
                    ii = indices[b : b + 16]
                    B = len(ii)
                    tokens = torch.tensor(
                        [self.tok.encode(seqs[i]) for i in ii], device=self.device
                    )
                    remain = torch.zeros((B, L), dtype=torch.bool, device=self.device)
                    for j, i in enumerate(ii):
                        remain[j, positions[i]] = True
                    tokens[:, 1:-1].masked_fill_(remain, self.tok.mask_token_id)
                    per = max(1, nmask // steps)
                    for st in range(steps):
                        take = (
                            min(per, nmask - st * per) if st < steps - 1 else nmask - st * per
                        )
                        if take <= 0:
                            break
                        logits = (
                            self.model(sequence_tokens=tokens)
                            .sequence_logits[:, 1:-1]
                            .float()
                            .index_select(-1, self.ids)
                            / temperature
                        )
                        for a in self.pl.BANNED_AA:
                            if a in self.aa:
                                logits[:, :, self.aa.index(a)] = float("-inf")
                        pp = logits.softmax(-1)
                        prob, idx = pp.topk(min(top_k, len(self.aa)), dim=-1)
                        selected = torch.multinomial(
                            prob.reshape(-1, prob.shape[-1]), 1
                        ).reshape(B, L, 1)
                        samples = self.ids[idx.gather(-1, selected).squeeze(-1)]
                        confidence = pp.max(-1).values.masked_fill(~remain, float("-inf"))
                        pos = confidence.topk(take, dim=-1).indices
                        tokens[:, 1:-1].scatter_(1, pos, samples.gather(1, pos))
                        remain.scatter_(1, pos, False)
                        self.batch_calls += 1
                        self.sequence_forward_equivalents += B
                    if remain.any():
                        raise ValueError("Unfilled masks")
                    for i, tokensrow in zip(ii, tokens[:, 1:-1].cpu().tolist()):
                        candidate = "".join(self.toaa[t] for t in tokensrow)
                        if any(
                            a != b
                            for j, (a, b) in enumerate(zip(seqs[i], candidate))
                            if j not in positions[i]
                        ):
                            raise ValueError("Unmasked residue changed")
                        outseq[i] = candidate
        return outseq


def repair_many(
    initial,
    engine,
    predictor,
    mode="agent",
    guard=False,
    rounds=3,
    seed=42,
    tolerance=0.0,
    temperature=0.72,
    top_k=20,
):

    current = list(initial)
    scores = [engine.score(s) for s in current]
    initial_scores = list(scores)
    failures = [Counter() for _ in current]
    traces = []
    rng = random.Random(seed)
    accepted = [0] * len(current)
    before_calls = predictor.batch_calls
    before_enc = predictor.sequence_encodings
    if guard:
        preds = predictor.predict(current)
    engine.reset()
    if mode == "none":
        rounds = 0
    start = time.time()
    for rnd in range(rounds):
        sources = initial if mode == "bestofn" else current
        positions = []
        actions = []
        reasons = []
        for i, s in enumerate(sources):
            k = min(len(s), max(2, int(len(s) * 0.3)))
            if mode == "agent":
                action, pos, reason = choose_action(
                    s,
                    diagnose_defects(s),
                    tuple(t for t, n in failures[i].items() if n >= 1),
                    k,
                    0.3,
                    2,
                )
                pos = sorted(set(pos or []))[:k]

                if len(pos) < k:
                    pos += rng.sample([j for j in range(len(s)) if j not in pos], k - len(pos))
                action = action or "budget_matched_fallback"
            else:
                action = "blind_resample" if mode == "bestofn" else "broad_remask"
                pos = rng.sample(range(len(s)), k)
                reason = "random_positions"
            positions.append(sorted(pos))
            actions.append(action)
            reasons.append(reason)
        proposed = engine.regenerate(
            sources,
            positions,
            steps=3,
            temperature=temperature,
            seed=seed * 100 + rnd,
            top_k=top_k,
        )
        newpred = predictor.predict(proposed) if guard else [None] * len(proposed)
        for i, new in enumerate(proposed):
            score = engine.score(new)
            gain = score - scores[i]
            allow = True
            deltas = {
                "target_delta": None,
                "specificity_delta": None,
                "min_specificity_delta": None,
            }
            if guard:
                allow, deltas = guarded_accept(preds[i], newpred[i], tolerance)
            take = gain > 0.02 and allow
            traces.append(
                dict(
                    candidate_index=i,
                    round=rnd + 1,
                    action=actions[i],
                    action_reason=reasons[i],
                    positions=json.dumps(positions[i]),
                    source_sequence=sources[i],
                    previous_sequence=current[i],
                    proposal_sequence=new,
                    physical_before=scores[i],
                    physical_proposed=score,
                    physical_gain=gain,
                    guard_used=int(guard),
                    guard_pass=int(allow),
                    accepted=int(take),
                    **deltas
                )
            )
            if take:
                current[i] = new
                scores[i] = score
                accepted[i] += 1
                failures[i].clear()
                if guard:
                    preds[i] = newpred[i]
            elif reasons[i].startswith("dominant"):
                typ = reasons[i].split("=")[1].split("(")[0]
                failures[i][typ] += 1
        print(
            mode,
            "guard",
            guard,
            "round",
            rnd + 1,
            "accepted",
            sum(t["accepted"] for t in traces if t["round"] == rnd + 1),
            flush=True,
        )
    usage = dict(
        generator_batch_forward_calls=engine.batch_calls,
        generator_sequence_forward_equivalents=engine.sequence_forward_equivalents,
        guidance_batch_forward_calls=(predictor.batch_calls - before_calls) if guard else 0,
        guidance_sequence_encodings=(predictor.sequence_encodings - before_enc) if guard else 0,
        guidance_logical_requests=(len(initial) * (rounds + 1)) if guard else 0,
        wall_seconds=time.time() - start,
    )
    rows = []
    for i, (before, after) in enumerate(zip(initial, current)):
        rows.append(
            dict(
                candidate_index=i,
                initial_sequence=before,
                sequence=after,
                score_before=initial_scores[i],
                score_common=scores[i],
                defect_before=float(total_defect(diagnose_defects(before))),
                defect_after=float(total_defect(diagnose_defects(after))),
                n_accepted=accepted[i],
            )
        )
    return rows, traces, usage
