from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

AA_SET = set("ACDEFGHIKLMNPQRSTVWY")

CONSERVATIVE_GROUPS = [
    "KR",
    "ILVM",
    "FWY",
    "DE",
    "NQ",
    "ST",
    "AG",
]
_CONS: Dict[str, str] = {}
for _g in CONSERVATIVE_GROUPS:
    for _a in _g:
        _CONS[_a] = _g


def ungapped_identity(a: str, b: str) -> float:

    if not a or not b:
        return 0.0
    if len(a) < len(b):
        a, b = b, a
    la, lb = len(a), len(b)
    best = 0
    for off in range(-(lb - 1), la):
        m = 0
        for j in range(lb):
            i = off + j
            if 0 <= i < la and a[i] == b[j]:
                m += 1
        if m > best:
            best = m
    return best / lb


def build_families(
    sequences: Sequence[str], threshold: float = 0.7, k: int = 3, max_compare: int = 50
) -> List[int]:
    def kmers(s):
        return frozenset(s[i : i + k] for i in range(len(s) - k + 1))

    order = sorted(range(len(sequences)), key=lambda i: -len(sequences[i]))
    fam = [-1] * len(sequences)
    reps: List[str] = []
    inv: Dict[str, set] = {}

    for idx in order:
        s = sequences[idx]
        ks = kmers(s)
        if not ks:
            fam[idx] = len(reps)
            reps.append(s)
            continue
        shared: Dict[int, int] = {}
        for km in ks:
            for cid in inv.get(km, ()):
                shared[cid] = shared.get(cid, 0) + 1
        hit = -1
        for cid in sorted(shared, key=lambda c: -shared[c])[:max_compare]:
            if ungapped_identity(s, reps[cid]) >= threshold:
                hit = cid
                break
        if hit >= 0:
            fam[idx] = hit
        else:
            cid = len(reps)
            reps.append(s)
            fam[idx] = cid
            for km in ks:
                inv.setdefault(km, set()).add(cid)
    return fam


def make_conservative_mutant(seq: str, n_mut: int, rng: random.Random) -> str:

    chars = list(seq)
    n = len(chars)
    if n == 0:
        return seq
    positions = rng.sample(range(n), min(n_mut, n))
    for p in positions:
        grp = _CONS.get(chars[p])
        if not grp or len(grp) < 2:
            continue
        alt = [c for c in grp if c != chars[p]]
        if alt:
            chars[p] = rng.choice(alt)
    out = "".join(chars)
    return out if out != seq else seq


class AnalogSampler:
    def __init__(
        self,
        sequences: Sequence[str],
        families: Sequence[int],
        seed: int = 42,
        mut_frac: float = 0.10,
        mut_min: int = 1,
        mut_max: int = 3,
    ):
        self.sequences = list(sequences)
        self.families = list(families)
        self.rng = random.Random(seed)
        self.mut_frac = mut_frac
        self.mut_min = mut_min
        self.mut_max = mut_max

        self.by_family: Dict[int, List[int]] = {}
        for i, f in enumerate(self.families):
            self.by_family.setdefault(f, []).append(i)

        self.n_real_available = sum(
            1 for i, f in enumerate(self.families) if len(self.by_family[f]) >= 2
        )

    def stats(self) -> str:
        n_fam = len(self.by_family)
        multi = sum(1 for v in self.by_family.values() if len(v) >= 2)
        return (
            f"{len(self.sequences)} 条 → {n_fam} 个家族, "
            f"其中 {multi} 个含 ≥2 条; "
            f"{self.n_real_available}/{len(self.sequences)} 条有真实类似物, "
            f"其余用合成保守突变"
        )

    def sample(self, idx: int) -> Tuple[str, bool]:

        fam = self.families[idx]
        members = [j for j in self.by_family.get(fam, []) if j != idx]
        if members:
            return self.sequences[self.rng.choice(members)], True
        seq = self.sequences[idx]
        k = max(self.mut_min, min(self.mut_max, int(round(len(seq) * self.mut_frac))))
        return make_conservative_mutant(seq, k, self.rng), False


def _mean_pool(hidden, mask):

    import torch.nn.functional as F

    m = mask.unsqueeze(-1).float()
    return F.normalize((hidden * m).sum(1) / m.sum(1).clamp(min=1), p=2, dim=-1)


def _pad_token_lists(token_lists, pad_id, device, min_len=0):
    import torch

    max_len = max([len(t) for t in token_lists] + [min_len])
    out = torch.full((len(token_lists), max_len), pad_id, dtype=torch.long, device=device)
    msk = torch.zeros((len(token_lists), max_len), dtype=torch.bool, device=device)
    for i, t in enumerate(token_lists):
        out[i, : len(t)] = torch.tensor(t, dtype=torch.long, device=device)
        msk[i, : len(t)] = True
    return out, msk


def shuffle_token_row(
    tokens_row, length, min_diff_frac=0.3, rng: Optional[random.Random] = None
):

    rng = rng or random
    core = tokens_row[1 : length - 1]
    if len(core) < 3:
        return None
    shuffled = list(core)
    for _ in range(10):
        rng.shuffle(shuffled)
        if sum(1 for a, b in zip(core, shuffled) if a != b) >= len(core) * min_diff_frac:
            break
    else:
        return None
    return [tokens_row[0]] + shuffled + [tokens_row[length - 1]]


def compute_contrastive(
    model,
    b_seq,
    lengths,
    analog_tokens_list,
    pad_id,
    device,
    margin_shuffle: float = 0.5,
    margin_triplet: float = 0.30,
    margin_real: float = 0.15,
    w_hinge: float = 1.0,
    w_triplet: float = 1.0,
    w_real: float = 1.0,
    n_shuffle: int = 1,
    rng: Optional[random.Random] = None,
    autocast_ctx=None,
):

    import torch
    import torch.nn.functional as F
    from contextlib import nullcontext

    rng = rng or random
    ctx = autocast_ctx if autocast_ctx is not None else nullcontext()
    B = b_seq.size(0)

    orig_rows, analog_rows, shuffle_rows, shuf_owner = [], [], [], []
    for i in range(B):
        L = int(lengths[i].item())
        row = b_seq[i, :L].tolist()
        if L < 5:
            continue
        orig_rows.append((i, row))
        analog_rows.append(analog_tokens_list[i])
        for _ in range(n_shuffle):
            sh = shuffle_token_row(row, L, rng=rng)
            if sh is not None:
                shuffle_rows.append(sh)
                shuf_owner.append(len(orig_rows) - 1)

    if len(orig_rows) < 2 or not shuffle_rows:
        return torch.tensor(0.0, device=device), {}

    n_o = len(orig_rows)
    n_a = len(analog_rows)
    all_rows = [r for _, r in orig_rows] + analog_rows + shuffle_rows
    tokens, mask = _pad_token_lists(all_rows, pad_id, device)

    with ctx:
        out = model(sequence_tokens=tokens)
        emb = out.embeddings.float()
    pooled = _mean_pool(emb, mask)

    E_o = pooled[:n_o]
    E_a = pooled[n_o : n_o + n_a]
    E_s = pooled[n_o + n_a :]

    cos_oa = (E_o * E_a).sum(-1)
    owner = torch.tensor(shuf_owner, device=device, dtype=torch.long)
    cos_os = (E_o[owner] * E_s).sum(-1)

    l_hinge = torch.clamp(cos_os - (1.0 - margin_shuffle), min=0.0).mean()

    l_triplet = torch.clamp(margin_triplet - (cos_oa[owner] - cos_os), min=0.0).mean()

    perm = torch.arange(n_o, device=device)
    if n_o > 1:
        shift = rng.randint(1, n_o - 1)
        perm = (perm + shift) % n_o
    cos_oo = (E_o * E_o[perm]).sum(-1)
    l_real = torch.clamp(margin_real - (cos_oa - cos_oo), min=0.0).mean()

    total = w_hinge * l_hinge + w_triplet * l_triplet + w_real * l_real
    parts = {
        "hinge": float(l_hinge.item()),
        "triplet": float(l_triplet.item()),
        "real_margin": float(l_real.item()),
        "cos_analog": float(cos_oa.mean().item()),
        "cos_shuffle": float(cos_os.mean().item()),
        "cos_other": float(cos_oo.mean().item()),
    }
    return total, parts


def compute_embedding_anchor(model, frozen_ref, b_seq, lengths, device, autocast_ctx=None):

    import torch
    from contextlib import nullcontext

    ctx = autocast_ctx if autocast_ctx is not None else nullcontext()
    mask = torch.zeros_like(b_seq, dtype=torch.bool)
    for i in range(b_seq.size(0)):
        mask[i, : int(lengths[i].item())] = True

    with ctx:
        cur = model(sequence_tokens=b_seq).embeddings.float()
    with torch.no_grad(), ctx:
        ref = frozen_ref(sequence_tokens=b_seq).embeddings.float()

    p_cur = _mean_pool(cur, mask)
    p_ref = _mean_pool(ref, mask).detach()
    return (1.0 - (p_cur * p_ref).sum(-1)).mean()


if __name__ == "__main__":
    rng = random.Random(0)

    seq = "KWKLFKKIGIGKFLHSAK"
    print(f"原序列   {seq}")
    for k in (1, 2, 3):
        m = make_conservative_mutant(seq, k, rng)
        diff = sum(1 for a, b in zip(seq, m) if a != b)
        chg_o = sum(1 for c in seq if c in "KR") - sum(1 for c in m if c in "KR")
        print(f"  {k} 突变  {m}  实际改动 {diff} 位, K/R 数变化 {chg_o}")

    base_seqs = []
    fams_true = []
    for f in range(30):
        base = "".join(rng.choice("KRLIGAFVSW") for _ in range(18))
        base_seqs.append(base)
        fams_true.append(f)
        for _ in range(rng.randint(0, 2)):
            base_seqs.append(make_conservative_mutant(base, 2, rng))
            fams_true.append(f)
    fam = build_families(base_seqs, 0.7)
    import collections

    g = collections.defaultdict(set)
    for t, p in zip(fams_true, fam):
        g[t].add(p)
    ok = sum(1 for v in g.values() if len(v) == 1)
    print(f"\n家族聚类: {len(base_seqs)} 条 → {len(set(fam))} 簇, " f"真实家族完整聚合 {ok}/{len(g)}")

    sampler = AnalogSampler(base_seqs, fam, seed=1)
    print(f"AnalogSampler: {sampler.stats()}")
    n_real = sum(1 for i in range(len(base_seqs)) if sampler.sample(i)[1])
    print(f"  抽样 {len(base_seqs)} 次, {n_real} 次拿到真实类似物")

    for i in (0, 1, 2):
        a, is_real = sampler.sample(i)
        print(
            f"  [{i}] {base_seqs[i]}  →  {a}  "
            f"({'真实家族成员' if is_real else '合成突变'}, "
            f"identity {ungapped_identity(base_seqs[i], a):.3f})"
        )
