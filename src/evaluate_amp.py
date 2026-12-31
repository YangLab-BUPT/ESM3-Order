import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(AA)
CHARGE_MAP = {"K": 1.0, "R": 1.0, "H": 0.5, "D": -1.0, "E": -1.0}
EISENBERG = {
    "A": 0.62,
    "R": -2.53,
    "N": -0.78,
    "D": -0.90,
    "C": 0.29,
    "Q": -0.85,
    "E": -0.74,
    "G": 0.48,
    "H": -0.40,
    "I": 1.38,
    "L": 1.06,
    "K": -1.50,
    "M": 0.64,
    "F": 1.19,
    "P": 0.12,
    "S": -0.18,
    "T": -0.05,
    "W": 0.81,
    "Y": 0.26,
    "V": 1.08,
}


def read_fasta(path):
    if not os.path.exists(path):
        sys.exit(f"文件不存在: {path}")
    out, hdr, buf = [], None, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if hdr is not None:
                    out.append((hdr, "".join(buf).upper()))
                hdr, buf = line[1:].strip(), []
            else:
                buf.append(line)
    if hdr is not None:
        out.append((hdr, "".join(buf).upper()))
    return [(h, s) for h, s in out if s and all(c in AA_SET for c in s)]


def read_manifest(path):

    if not os.path.exists(path):
        sys.exit(f"manifest 不存在: {path}")
    groups = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[row["subset"]].append(
                (
                    row["id"],
                    row["sequence"],
                    int(row["label"]),
                    int(row.get("length", len(row["sequence"]))),
                )
            )
    return groups


def metrics(y_true, y_prob, thr=0.5):
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= thr).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))
    mcc = (tp * tn - fp * fn) / den
    order = np.argsort(-np.asarray(y_prob))
    lab = y_true[order]
    npos, nneg = int(lab.sum()), int((1 - lab).sum())
    auc, run = 0.0, 0
    for l in lab:
        if l == 1:
            run += 1
        else:
            auc += run
    auc = auc / max(npos * nneg, 1)
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "f1": f1,
        "mcc": mcc,
        "auroc": auc,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
    }


def comp_feat(seq, with_order=False):
    n = len(seq)
    cnt = Counter(seq)
    f = [cnt.get(a, 0) / n for a in AA]
    if not with_order:
        return f
    sin_s = cos_s = 0.0
    for i, a in enumerate(seq):
        th = math.radians(i * 100.0)
        h = EISENBERG.get(a, 0.0)
        sin_s += h * math.sin(th)
        cos_s += h * math.cos(th)
    uh = math.sqrt(sin_s**2 + cos_s**2) / n
    half = max(n // 2, 1)
    nt = sum(CHARGE_MAP.get(a, 0.0) for a in seq[:half])
    ct = sum(CHARGE_MAP.get(a, 0.0) for a in seq[half:])
    return f + [uh, abs(nt - ct)]


def in_window(s, args):
    return args.min_len <= len(s) <= args.max_len


def load_train(args, verbose=True):

    pos_all = [s for _, s in read_fasta(args.train_pos)]
    neg_all = [s for _, s in read_fasta(args.train_neg)]
    pos = [s for s in pos_all if in_window(s, args)]
    neg = [s for s in neg_all if in_window(s, args)]
    pos = list(dict.fromkeys(pos))
    neg = list(dict.fromkeys(neg))
    if verbose:
        print(
            f"  长度窗口 {args.min_len}–{args.max_len}: "
            f"正 {len(pos_all)}→{len(pos)}, 负 {len(neg_all)}→{len(neg)}"
        )
    return pos, neg


def collect_sequences(args):

    pos, neg = load_train(args)
    seqs = list(pos) + list(neg)
    n_skip = 0
    for rows in read_manifest(args.manifest).values():
        for _, s, _, _ in rows:
            if in_window(s, args):
                seqs.append(s)
            else:
                n_skip += 1
    if n_skip:
        print(f"  manifest 中 {n_skip} 条序列在窗口外, 已跳过")
    return list(dict.fromkeys(seqs))


ESM2_ALIASES = {
    "esm2-8m": "facebook/esm2_t6_8M_UR50D",
    "esm2-35m": "facebook/esm2_t12_35M_UR50D",
    "esm2-150m": "facebook/esm2_t30_150M_UR50D",
    "esm2-650m": "facebook/esm2_t33_650M_UR50D",
    "esm2-3b": "facebook/esm2_t36_3B_UR50D",
}


def _load_esm3(args, torch, device):

    from esm.models.esm3 import ESM3
    from peft import PeftModel

    base = ESM3.from_pretrained(args.esm3_model, device=torch.device("cpu")).float()
    if args.encoder == "vanilla":
        print("  *** VANILLA ESM3 (no LoRA) ***")
        model = base.to(device)
    else:
        if not args.ft_ckpt:
            sys.exit("--encoder ft 需要同时提供 --ft_ckpt")
        print(f"  Loading LoRA: {args.ft_ckpt}")
        model = PeftModel.from_pretrained(base, args.ft_ckpt).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    seq_tok = base.tokenizers.sequence
    pad_id = getattr(seq_tok, "pad_token_id", 0)

    def embed(seqs):
        toks = []
        for s in seqs:
            e = seq_tok.encode(s)
            toks.append(e.tolist() if hasattr(e, "tolist") else list(e))
        maxlen = max(len(t) for t in toks)
        ids = torch.full((len(seqs), maxlen), pad_id, dtype=torch.long)
        for k, t in enumerate(toks):
            ids[k, : len(t)] = torch.tensor(t, dtype=torch.long)
        out = model(sequence_tokens=ids.to(device))
        H = out.embeddings

        return torch.stack([H[k, 1 : len(s) + 1, :].mean(0) for k, s in enumerate(seqs)])

    return embed


def _load_esm2(args, torch, device):

    try:
        from transformers import AutoTokenizer, EsmModel
    except ImportError:
        sys.exit("ESM2 需要 transformers:  pip install transformers")

    name = ESM2_ALIASES.get(args.esm2_model.lower(), args.esm2_model)
    print(f"  Loading ESM2: {name}")
    tok = AutoTokenizer.from_pretrained(name)
    model = EsmModel.from_pretrained(name).to(device).float().eval()
    for p in model.parameters():
        p.requires_grad = False

    def embed(seqs):
        enc = tok(
            list(seqs), padding=True, truncation=True, max_length=1024, return_tensors="pt"
        ).to(device)
        out = model(**enc)
        H = out.last_hidden_state

        return torch.stack([H[k, 1 : len(s) + 1, :].mean(0) for k, s in enumerate(seqs)])

    return embed


def run_extract(args):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[extract] encoder={args.encoder}  device={device}")

    if args.encoder == "esm2":
        embed = _load_esm2(args, torch, device)
    else:
        embed = _load_esm3(args, torch, device)

    uniq = collect_sequences(args)
    L = [len(s) for s in uniq]
    print(f"  唯一序列 {len(uniq)} 条, 长度 {min(L)}–{max(L)}")

    order = sorted(range(len(uniq)), key=lambda i: len(uniq[i]))

    batches, cur = [], []
    for i in order:
        n = len(uniq[i]) + 2
        trial = cur + [i]
        longest = max(len(uniq[j]) + 2 for j in trial)
        if cur and (
            len(trial) * longest * longest > args.max_sq_tokens or len(trial) > args.max_batch
        ):
            batches.append(cur)
            cur = [i]
        else:
            cur = trial
    if cur:
        batches.append(cur)
    print(f"  批数 {len(batches)} (B·L² 预算 {args.max_sq_tokens}, " f"单批上限 {args.max_batch} 条)")

    embs = [None] * len(uniq)

    def run_batch(idxs):
        vecs = embed([uniq[i] for i in idxs]).float().cpu()
        for k, i in enumerate(idxs):
            embs[i] = vecs[k]
        del vecs

    n_oom = 0
    with torch.no_grad():
        for bi, idxs in enumerate(batches):
            queue = [idxs]
            while queue:
                cur_idx = queue.pop()
                try:
                    run_batch(cur_idx)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if len(cur_idx) == 1:
                        print(f"    !! 单条序列也放不下 " f"(长度 {len(uniq[cur_idx[0]])}), 跳过")
                        embs[cur_idx[0]] = torch.zeros(
                            embs[next(j for j in range(len(embs)) if embs[j] is not None)].shape
                        )
                        continue
                    n_oom += 1
                    h = len(cur_idx) // 2
                    queue.extend([cur_idx[:h], cur_idx[h:]])
            if (bi + 1) % 100 == 0 or bi + 1 == len(batches):
                print(
                    f"    batch {bi+1}/{len(batches)}"
                    + (f"   (OOM 自动拆分 {n_oom} 次)" if n_oom else "")
                )

    missing = [i for i, e in enumerate(embs) if e is None]
    if missing:
        sys.exit(f"有 {len(missing)} 条序列未能提取, 请减小 --max_sq_tokens")
    mat = torch.stack(embs)
    torch.save(
        {
            "sequences": uniq,
            "embeddings": mat,
            "embed_dim": mat.shape[1],
            "encoder": args.encoder,
            "model_name": (args.esm2_model if args.encoder == "esm2" else args.esm3_model),
            "ft_ckpt": args.ft_ckpt if args.encoder == "ft" else None,
        },
        args.out,
    )
    print(f"  已保存 {args.out}   shape={tuple(mat.shape)}")


def build_head(torch, nn, in_dim, hidden, dropout):
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, hidden // 2),
        nn.LayerNorm(hidden // 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden // 2, 2),
    )


def evaluate_all(prob_pos, prob_hard, prob_easy, pos_len, hard_len, thr=0.5):

    y = [1] * len(prob_pos) + [0] * (len(prob_hard) + len(prob_easy))
    p = list(prob_pos) + list(prob_hard) + list(prob_easy)
    res = {"full": metrics(y, p, thr)}
    res["hard_specificity"] = (
        float((np.asarray(prob_hard) < thr).mean()) if len(prob_hard) else float("nan")
    )
    res["easy_specificity"] = (
        float((np.asarray(prob_easy) < thr).mean()) if len(prob_easy) else float("nan")
    )
    res["hard_mean_prob"] = float(np.mean(prob_hard)) if len(prob_hard) else float("nan")
    res["easy_mean_prob"] = float(np.mean(prob_easy)) if len(prob_easy) else float("nan")
    res["pos_recall"] = (
        float((np.asarray(prob_pos) >= thr).mean()) if len(prob_pos) else float("nan")
    )

    bins = {}
    hl = np.asarray(hard_len)
    ph = np.asarray(prob_hard)
    for lo in range(10, 50, 10):
        m = (hl >= lo) & (hl < lo + 10)
        if m.sum() >= 20:
            bins[f"{lo}-{lo+9}"] = {
                "n": int(m.sum()),
                "specificity": float((ph[m] < thr).mean()),
            }
    res["hard_specificity_by_length"] = bins
    return res


def run_train(args):
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(args.emb, weights_only=False)
    lookup = {s: i for i, s in enumerate(blob["sequences"])}
    E = blob["embeddings"].float()
    D = blob["embed_dim"]
    print(f"\n[train] tag={args.tag}  encoder={blob.get('encoder')}  dim={D}")

    def vec(seqs):
        miss = [s for s in seqs if s not in lookup]
        if miss:
            sys.exit(f"有 {len(miss)} 条序列不在 embedding 缓存中, " f"请确认 extract 与 train 用了同一组输入文件。")
        return E[[lookup[s] for s in seqs]]

    tr_pos, tr_neg = load_train(args)
    groups = read_manifest(args.manifest)

    def win(rows):
        return [r for r in rows if in_window(r[1], args)]

    pos_rows = win([r for k, v in groups.items() if k.startswith("positive") for r in v])
    hard_rows = win(groups.get("hard_negative", []))
    easy_rows = win(groups.get("easy_negative", []))
    if not hard_rows:
        sys.exit("manifest 中没有 hard_negative, 请先运行 manifest preparation")

    print(f"  训练: 正 {len(tr_pos)} / 负 {len(tr_neg)}")
    print(f"  测试: 正 {len(pos_rows)}  hard {len(hard_rows)}  " f"easy {len(easy_rows)}")

    Xtr = torch.cat([vec(tr_pos), vec(tr_neg)])
    ytr = torch.cat(
        [torch.ones(len(tr_pos), dtype=torch.long), torch.zeros(len(tr_neg), dtype=torch.long)]
    )
    Xpos = vec([r[1] for r in pos_rows])
    Xhard = vec([r[1] for r in hard_rows])
    Xeasy = vec([r[1] for r in easy_rows]) if easy_rows else torch.empty(0, D)
    pos_len = [r[3] for r in pos_rows]
    hard_len = [r[3] for r in hard_rows]

    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr_n = ((Xtr - mu) / sd).to(device)
    ytr_d = ytr.to(device)
    Xpos_n = ((Xpos - mu) / sd).to(device)
    Xhard_n = ((Xhard - mu) / sd).to(device)
    Xeasy_n = ((Xeasy - mu) / sd).to(device) if len(Xeasy) else Xeasy.to(device)

    w = torch.tensor(
        [len(ytr) / (2 * (ytr == 0).sum().item()), len(ytr) / (2 * (ytr == 1).sum().item())],
        dtype=torch.float32,
        device=device,
    )
    print(f"  类别权重: 负 {w[0]:.3f} / 正 {w[1]:.3f}")

    runs, seed_preds = [], []
    for seed in range(args.n_seeds):
        torch.manual_seed(args.seed + seed)
        head = build_head(torch, nn, D, args.hidden_dim, args.dropout).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        lossf = nn.CrossEntropyLoss(weight=w)
        n = len(ytr_d)
        for ep in range(args.epochs):
            head.train()
            perm = torch.randperm(n, device=device)
            tot = 0.0
            for i in range(0, n, args.batch_size):
                b = perm[i : i + args.batch_size]
                opt.zero_grad()
                loss = lossf(head(Xtr_n[b]), ytr_d[b])
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            if (ep + 1) % 10 == 0:
                print(f"    seed {seed} epoch {ep+1}/{args.epochs} " f"loss={tot/n:.4f}")

        head.eval()
        with torch.no_grad():

            def pr(X):
                if len(X) == 0:
                    return np.array([])
                return torch.softmax(head(X), -1)[:, 1].cpu().numpy()

            p_pos, p_hard, p_easy = pr(Xpos_n), pr(Xhard_n), pr(Xeasy_n)
            r = evaluate_all(p_pos, p_hard, p_easy, pos_len, hard_len, args.threshold)
        runs.append(r)
        seed_preds.append((p_pos, p_hard, p_easy))
        print(
            f"    seed {seed}: MCC={r['full']['mcc']:.4f}  "
            f"hard_spec={r['hard_specificity']:.4f}"
        )

    summary = summarize(runs)
    summary.update(
        {
            "tag": args.tag,
            "encoder": blob.get("encoder"),
            "embed_dim": D,
            "n_seeds": args.n_seeds,
            "n_train_pos": len(tr_pos),
            "n_train_neg": len(tr_neg),
            "n_test_pos": len(pos_rows),
            "n_hard": len(hard_rows),
            "n_easy": len(easy_rows),
        }
    )
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"result_{args.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print_summary(summary)
    print(f"\n  已保存 {path}")

    ppath = os.path.join(args.out_dir, f"preds_{args.tag}.npz")
    np.savez_compressed(
        ppath,
        pos_prob=np.stack([s[0] for s in seed_preds]),
        hard_prob=np.stack([s[1] for s in seed_preds]),
        easy_prob=np.stack([s[2] for s in seed_preds])
        if len(seed_preds[0][2])
        else np.zeros((args.n_seeds, 0)),
        pos_id=np.array([r[0] for r in pos_rows]),
        hard_id=np.array([r[0] for r in hard_rows]),
        easy_id=np.array([r[0] for r in easy_rows]),
        hard_seq=np.array([r[1] for r in hard_rows]),
        hard_len=np.array(hard_len),
        threshold=np.array([args.threshold]),
    )
    print(f"  已保存 {ppath}")


def summarize(runs):

    out = {"full": {}, "per_length": {}}
    for k in runs[0]["full"]:
        v = [r["full"][k] for r in runs]
        out["full"][k] = {"mean": float(np.mean(v)), "std": float(np.std(v))}
    for k in [
        "hard_specificity",
        "easy_specificity",
        "hard_mean_prob",
        "easy_mean_prob",
        "pos_recall",
    ]:
        v = [r[k] for r in runs]
        out[k] = {"mean": float(np.mean(v)), "std": float(np.std(v))}
    keys = set()
    for r in runs:
        keys |= set(r["hard_specificity_by_length"])
    for k in sorted(keys):
        v = [
            r["hard_specificity_by_length"][k]["specificity"]
            for r in runs
            if k in r["hard_specificity_by_length"]
        ]
        n = [
            r["hard_specificity_by_length"][k]["n"]
            for r in runs
            if k in r["hard_specificity_by_length"]
        ][0]
        out["per_length"][k] = {"n": n, "mean": float(np.mean(v)), "std": float(np.std(v))}
    return out


def print_summary(s):
    def ms(d):
        return f"{d['mean']:.4f} ± {d['std']:.4f}"

    print(f"\n  {'─'*58}")
    print(f"  {s.get('tag','')}  ({s.get('n_seeds',1)} seeds)")
    print(f"  {'─'*58}")
    print(f"  全测试集   MCC         {ms(s['full']['mcc'])}")
    print(f"             AUROC       {ms(s['full']['auroc'])}")
    print(f"             F1          {ms(s['full']['f1'])}")
    print(f"             Accuracy    {ms(s['full']['accuracy'])}")
    print(f"             Recall      {ms(s['full']['recall'])}")
    print(f"             Specificity {ms(s['full']['specificity'])}")
    print(f"  hard negative specificity   {ms(s['hard_specificity'])}  ★")
    print(f"  easy negative specificity   {ms(s['easy_specificity'])}")
    if s.get("per_length"):
        print(f"\n  hard specificity 按长度:")
        for k, v in s["per_length"].items():
            print(f"    {k:>8s} aa  n={v['n']:>5d}  " f"{v['mean']:.4f} ± {v['std']:.4f}")


def run_baseline(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    tr_pos, tr_neg = load_train(args)
    groups = read_manifest(args.manifest)

    def win(rows):
        return [r for r in rows if in_window(r[1], args)]

    pos_rows = win([r for k, v in groups.items() if k.startswith("positive") for r in v])
    hard_rows = win(groups.get("hard_negative", []))
    easy_rows = win(groups.get("easy_negative", []))

    os.makedirs(args.out_dir, exist_ok=True)
    for with_order, tag in [(False, "baseline_composition"), (True, "baseline_composition_uH")]:
        print(f"\n[baseline] {tag}")
        Xtr = np.array([comp_feat(s, with_order) for s in tr_pos + tr_neg])
        ytr = np.array([1] * len(tr_pos) + [0] * len(tr_neg))
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=args.seed)
        clf.fit(sc.transform(Xtr), ytr)

        def pr(rows):
            if not rows:
                return np.array([])
            X = np.array([comp_feat(r[1], with_order) for r in rows])
            return clf.predict_proba(sc.transform(X))[:, 1]

        r = evaluate_all(
            pr(pos_rows),
            pr(hard_rows),
            pr(easy_rows),
            [x[3] for x in pos_rows],
            [x[3] for x in hard_rows],
            args.threshold,
        )
        s = summarize([r])
        s.update(
            {
                "tag": tag,
                "encoder": "none",
                "n_seeds": 1,
                "n_train_pos": len(tr_pos),
                "n_train_neg": len(tr_neg),
                "n_test_pos": len(pos_rows),
                "n_hard": len(hard_rows),
                "n_easy": len(easy_rows),
            }
        )
        with open(os.path.join(args.out_dir, f"result_{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2, ensure_ascii=False)
        print_summary(s)


ROW_ORDER = [
    "baseline_composition",
    "baseline_composition_uH",
    "esm2-8m",
    "esm2-35m",
    "esm2-150m",
    "esm2-650m",
    "esm2-3b",
    "vanilla",
    "lam0",
    "ft",
]
ROW_LABEL = {
    "baseline_composition": "组成 (20维频率)",
    "baseline_composition_uH": "组成 + μH (手工顺序特征)",
    "esm2-8m": "ESM2-8M",
    "esm2-35m": "ESM2-35M",
    "esm2-150m": "ESM2-150M",
    "esm2-650m": "ESM2-650M",
    "esm2-3b": "ESM2-3B",
    "vanilla": "vanilla ESM3",
    "lam0": "LoRA λ=0 (仅分布学习)",
    "ft": "ESM3-FT (λ=2, 分布+顺序)",
}


def run_compare(args):
    files = sorted(glob.glob(os.path.join(args.out_dir, "result_*.json")))
    if not files:
        sys.exit(f"{args.out_dir} 下没有 result_*.json")
    res = {}
    for p in files:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        res[d.get("tag", os.path.basename(p))] = d

    tags = [t for t in ROW_ORDER if t in res] + [t for t in res if t not in ROW_ORDER]

    def cell(d):
        return f"{d['mean']:.3f}±{d['std']:.3f}" if d["std"] > 0 else f"{d['mean']:.3f}"

    print("\n" + "=" * 92)
    print(" AMP 分类: 顺序敏感性对照")
    print("=" * 92)
    print(
        f" {'模型':<28s} {'MCC':>13s} {'AUROC':>13s} {'F1':>13s} "
        f"{'hard spec':>13s} {'easy spec':>13s}"
    )
    print(f" {'-'*28} {'-'*13} {'-'*13} {'-'*13} {'-'*13} {'-'*13}")
    for t in tags:
        d = res[t]
        print(
            f" {ROW_LABEL.get(t,t):<28s} "
            f"{cell(d['full']['mcc']):>13s} "
            f"{cell(d['full']['auroc']):>13s} "
            f"{cell(d['full']['f1']):>13s} "
            f"{cell(d['hard_specificity']):>13s} "
            f"{cell(d['easy_specificity']):>13s}"
        )
    print("=" * 92)

    if "vanilla" in res and "ft" in res:
        a = res["vanilla"]["hard_specificity"]["mean"]
        b = res["ft"]["hard_specificity"]["mean"]
        sa = res["vanilla"]["hard_specificity"]["std"]
        sb = res["ft"]["hard_specificity"]["std"]
        print(f"\n hard negative specificity:")
        print(f"   vanilla ESM3  {a:.4f} ± {sa:.4f}")
        print(f"   ESM3-FT       {b:.4f} ± {sb:.4f}")
        print(f"   Δ             {b-a:+.4f}")
        pooled = math.sqrt((sa**2 + sb**2) / 2)
        if pooled > 1e-9:
            print(f"   Cohen's d     {(b-a)/pooled:+.2f}")
        if "lam0" in res:
            c = res["lam0"]["hard_specificity"]["mean"]
            print(f"\n   领域适应贡献   vanilla → λ=0 : {c-a:+.4f}")
            print(f"   顺序感知净贡献 λ=0 → λ=2     : {b-c:+.4f}  ★")
        else:
            print("\n   (缺 λ=0 消融臂: 当前 Δ 同时包含领域适应与顺序感知)")

    have = [t for t in tags if res[t].get("per_length")]
    if len(have) >= 2:
        keys = sorted({k for t in have for k in res[t]["per_length"]})
        print(f"\n hard specificity 按长度分层")
        print(f" {'模型':<28s}" + "".join(f"{k+' aa':>14s}" for k in keys))
        print(f" {'-'*28}" + "".join("  " + "-" * 12 for _ in keys))
        for t in have:
            line = f" {ROW_LABEL.get(t,t):<28s}"
            for k in keys:
                v = res[t]["per_length"].get(k)
                line += f"{cell(v):>14s}" if v else f"{'—':>14s}"
            print(line)
        print("\n 预期: 顺序感知带来的增益在短肽区间最大 (对应 R1 的长度依赖性)")


def binom_two_sided(b, c):

    n = b + c
    if n == 0:
        return 1.0
    if n <= 1000:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
        return min(1.0, 2 * tail)
    z = (abs(b - c) - 1) / math.sqrt(n)
    return math.erfc(z / math.sqrt(2))


def boot_ci(x_a, x_b, n_boot=10000, seed=0):

    rng = np.random.default_rng(seed)
    n = len(x_a)
    idx = rng.integers(0, n, size=(n_boot, n))
    d = x_b[idx].mean(1) - x_a[idx].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def source_of_id(sid):
    s = str(sid)
    if s.startswith("FRAG"):
        return "FRAG (生成片段)"
    tok = s.split("|")[0]
    for sep in ("_", ".", ":"):
        if sep in tok:
            tok = tok.split(sep)[0]
            break
    tok = "".join(ch for ch in tok if not ch.isdigit())
    return tok or "unknown"


def run_diagnose(args):
    pa = os.path.join(args.out_dir, f"preds_{args.a}.npz")
    pb = os.path.join(args.out_dir, f"preds_{args.b}.npz")
    for p in (pa, pb):
        if not os.path.exists(p):
            sys.exit(f"缺少 {p} —— 请用新版脚本重跑 train")
    A, B = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
    if not np.array_equal(A["hard_id"], B["hard_id"]):
        sys.exit("两个模型的 hard negative 顺序不一致, 无法配对比较")

    thr = float(A["threshold"][0])
    ha, hb = A["hard_prob"], B["hard_prob"]
    ids, lens = A["hard_id"], A["hard_len"]
    n = ha.shape[1]

    print("=" * 84)
    print(f" 配对诊断   A = {args.a}   B = {args.b}   " f"hard negative n = {n}")
    print("=" * 84)

    sa = (ha < thr).mean(1)
    sb = (hb < thr).mean(1)
    print("\n[1] 逐种子 hard specificity")
    print(f"  {'seed':>6s} {args.a:>12s} {args.b:>12s} {'差':>10s}")
    for i in range(len(sa)):
        print(f"  {i:>6d} {sa[i]:>12.4f} {sb[i]:>12.4f} {sb[i]-sa[i]:>+10.4f}")
    print(
        f"  {'均值':>6s} {sa.mean():>12.4f} {sb.mean():>12.4f} " f"{sb.mean()-sa.mean():>+10.4f}"
    )
    wins = int((sb[:, None] > sa[None, :]).sum())
    tot = len(sa) * len(sb)
    print(f"\n  B 高于 A 的种子配对: {wins}/{tot}")
    if wins == tot:
        import math as _m

        p_rank = 1.0 / _m.comb(len(sa) + len(sb), len(sa))
        print(f"  全部配对 B 均更高 → 秩和检验 p = {p_rank:.4f}")
    elif wins == 0:
        print("  全部配对 A 均更高")
    else:
        print("  两组交错, 种子层面无一致方向")
    print("  注: 种子只反映分类头初始化的随机性, 不是主要证据。")

    ra = ha.mean(0) < thr
    rb = hb.mean(0) < thr
    b_only = int((~ra & rb).sum())
    a_only = int((ra & ~rb).sum())
    both = int((ra & rb).sum())
    neither = int((~ra & ~rb).sum())
    p = binom_two_sided(a_only, b_only)
    lo, hi = boot_ci(ra.astype(float), rb.astype(float))

    print(f"\n[2] 逐序列配对检验 (McNemar, n={n})  ★ 主要证据")
    print(f"  两者都拒绝        {both:>6d}")
    print(f"  只有 {args.a:<10s} 拒绝 {a_only:>6d}")
    print(f"  只有 {args.b:<10s} 拒绝 {b_only:>6d}")
    print(f"  两者都漏          {neither:>6d}")
    print(f"\n  specificity  {args.a} = {ra.mean():.4f}   " f"{args.b} = {rb.mean():.4f}")
    print(f"  Δ = {rb.mean()-ra.mean():+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]")
    print(f"  McNemar p = {p:.4g}" + ("   显著" if p < 0.05 else "   不显著"))
    if lo <= 0 <= hi:
        print("  置信区间包含 0 → 无法断言两者有差异")

    print("\n[3] 按来源拆分 —— 判断 specificity 是真信号还是数据增强伪影")
    src = np.array([source_of_id(i) for i in ids])
    print(f"  {'来源':<18s} {'n':>7s} {args.a:>10s} {args.b:>10s} {'Δ':>9s}")
    print(f"  {'-'*18} {'-'*7} {'-'*10} {'-'*10} {'-'*9}")
    for s in sorted(set(src.tolist()), key=lambda x: -(src == x).sum()):
        m = src == s
        if m.sum() < 10:
            continue
        print(
            f"  {s:<18s} {int(m.sum()):>7d} {ra[m].mean():>10.4f} "
            f"{rb[m].mean():>10.4f} {rb[m].mean()-ra[m].mean():>+9.4f}"
        )
    nat = src != "FRAG (生成片段)"
    if nat.sum() >= 30 and (~nat).sum() >= 30:
        d_frag = rb[~nat].mean() - ra[~nat].mean()
        d_nat = rb[nat].mean() - ra[nat].mean()
        print(f"\n  {'':<14s} {'n':>6s} {args.a:>10s} {args.b:>10s} {'Δ':>9s}")
        print(
            f"  {'生成片段':<14s} {int((~nat).sum()):>6d} "
            f"{ra[~nat].mean():>10.4f} {rb[~nat].mean():>10.4f} "
            f"{d_frag:>+9.4f}"
        )
        print(
            f"  {'天然序列':<14s} {int(nat.sum()):>6d} "
            f"{ra[nat].mean():>10.4f} {rb[nat].mean():>10.4f} "
            f"{d_nat:>+9.4f}"
        )

        gap = ra[~nat].mean() - ra[nat].mean()
        print(f"\n  难度落差 (片段 − 天然, 以 {args.a} 计): {gap:+.4f}")
        if gap > 0.25:
            print("    ⚠ 片段远易于天然 → specificity 很大程度来自" "'这是被切断的蛋白片段'这一信号, 与抗菌活性无关。")
        else:
            print("    ✓ 片段未被平凡识别。")

        print(f"\n  Δ 集中度: 片段 {d_frag:+.4f}  vs  天然 {d_nat:+.4f}")
        if abs(d_nat) < 0.3 * abs(d_frag) and abs(d_frag) > 0.02:
            print("    ⚠ 效应几乎只出现在生成片段上, 天然序列上接近零。")
            print("      可能是来源效应(分布外序列)而非顺序效应。见下方交叉表。")
        elif abs(d_frag) > 1e-9 and abs(d_nat) >= 0.6 * abs(d_frag):
            print("    ✓ 两类来源上效应量级相当, 不像是数据增强造成的。")
        else:
            print("    效应在两类来源上不均等, 见下方交叉表。")

        print("\n  来源 × 长度交叉表 (解开来源与长度的共线)")
        print(
            f"  {'长度':>8s} {'来源':<10s} {'n':>6s} {args.a:>10s} "
            f"{args.b:>10s} {'Δ':>9s} {'95% CI':>20s}"
        )
        print(f"  {'-'*8} {'-'*10} {'-'*6} {'-'*10} {'-'*10} {'-'*9} {'-'*20}")
        cells = {}
        for lo_l in range(10, 60, 10):
            m_len = (lens >= lo_l) & (lens < lo_l + 10)
            for lab, m_src in [("片段", ~nat), ("天然", nat)]:
                m = m_len & m_src
                if m.sum() < 15:
                    continue
                d = rb[m].mean() - ra[m].mean()
                l2, h2 = boot_ci(ra[m].astype(float), rb[m].astype(float))
                cells[(lo_l, lab)] = (int(m.sum()), d, l2, h2)
                print(
                    f"  {f'{lo_l}-{lo_l+9}':>8s} {lab:<10s} "
                    f"{int(m.sum()):>6d} {ra[m].mean():>10.4f} "
                    f"{rb[m].mean():>10.4f} {d:>+9.4f} "
                    f"{f'[{l2:+.3f}, {h2:+.3f}]':>20s}"
                )

        shared = sorted(
            {lo for (lo, lab) in cells}
            & {lo for (lo, lab) in cells if lab == "天然"}
            & {lo for (lo, lab) in cells if lab == "片段"}
        )
        shared = [lo for lo in shared if (lo, "片段") in cells and (lo, "天然") in cells]
        print("\n  同长度区间内 片段 vs 天然 的 Δ 对比  ★ 判别依据")
        if not shared:
            print("    没有任何长度区间同时含足量的片段与天然样本,")
            print("    来源与长度完全共线, 无法从当前数据分离。")
            print("    解决办法: 在天然负样本已有的长度区间 (30-50) 额外生成片段,")
            print("    重跑 augment → build_hard_negatives → train。")
        else:
            for lo_l in shared:
                nf, df, lf, hf = cells[(lo_l, "片段")]
                nn, dn, ln_, hn = cells[(lo_l, "天然")]
                print(
                    f"    {lo_l}-{lo_l+9} aa:  "
                    f"片段 Δ={df:+.4f} (n={nf})   "
                    f"天然 Δ={dn:+.4f} (n={nn})"
                )
            dfs = [cells[(lo, "片段")][1] for lo in shared]
            dns = [cells[(lo, "天然")][1] for lo in shared]
            mf, mn = float(np.mean(dfs)), float(np.mean(dns))
            print(f"\n    同长度下平均: 片段 {mf:+.4f}   天然 {mn:+.4f}")
            if abs(mf - mn) < 0.03:
                print("    ✓ 同长度内两类来源的 Δ 接近 → 效应由长度驱动," " 不是生成数据的伪影。")
            elif mf > mn + 0.03:
                print("    ⚠ 同长度内片段的 Δ 明显更大 → 存在来源效应," " 短区间的增益不能全部归因于长度。")
            else:
                print("    同长度内天然的 Δ 反而更大, 需进一步检查。")

    print("\n[4] 按长度拆分")
    print(f"  {'长度':>10s} {'n':>7s} {args.a:>10s} {args.b:>10s} {'Δ':>9s} " f"{'95% CI':>22s}")
    for lo_l in range(10, 50, 10):
        m = (lens >= lo_l) & (lens < lo_l + 10)
        if m.sum() < 20:
            continue
        l2, h2 = boot_ci(ra[m].astype(float), rb[m].astype(float))
        print(
            f"  {f'{lo_l}-{lo_l+9}':>10s} {int(m.sum()):>7d} "
            f"{ra[m].mean():>10.4f} {rb[m].mean():>10.4f} "
            f"{rb[m].mean()-ra[m].mean():>+9.4f} "
            f"{f'[{l2:+.3f}, {h2:+.3f}]':>22s}"
        )

    out = {
        "a": args.a,
        "b": args.b,
        "n_hard": n,
        "threshold": thr,
        "mcnemar": {
            "both": both,
            "a_only": a_only,
            "b_only": b_only,
            "neither": neither,
            "p": p,
        },
        "specificity": {args.a: float(ra.mean()), args.b: float(rb.mean())},
        "delta": float(rb.mean() - ra.mean()),
        "ci95": [lo, hi],
        "by_source": {
            s: {
                "n": int((src == s).sum()),
                args.a: float(ra[src == s].mean()),
                args.b: float(rb[src == s].mean()),
            }
            for s in set(src.tolist())
            if (src == s).sum() >= 10
        },
    }
    pth = os.path.join(args.out_dir, f"diagnose_{args.a}_vs_{args.b}.json")
    with open(pth, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n 已保存 {pth}")


def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__
    )
    sub = p.add_subparsers(dest="cmd")

    def common(sp):
        sp.add_argument("--train_pos", required=True)
        sp.add_argument("--train_neg", required=True)
        sp.add_argument(
            "--manifest", required=True, help="manifest preparation 输出的 eval_manifest.csv"
        )
        sp.add_argument(
            "--min_len", type=int, default=10, help="长度窗口下界, 必须与 build_hard_negatives 一致"
        )
        sp.add_argument(
            "--max_len", type=int, default=50, help="长度窗口上界, 必须与 build_hard_negatives 一致"
        )

    ex = sub.add_parser("extract", help="提取并缓存 embedding")
    common(ex)
    ex.add_argument(
        "--encoder",
        choices=["vanilla", "ft", "esm2"],
        required=True,
        help="vanilla=预训练 ESM3, ft=ESM3+LoRA, esm2=ESM2 系列",
    )
    ex.add_argument("--ft_ckpt", default=None)
    ex.add_argument("--esm3_model", default="esm3_sm_open_v1")
    ex.add_argument(
        "--esm2_model",
        default="esm2-650m",
        help="ESM2 模型: esm2-8m / esm2-35m / esm2-150m / " "esm2-650m / esm2-3b, 或完整 HF 名称/本地路径",
    )
    ex.add_argument("--out", required=True)
    ex.add_argument(
        "--max_sq_tokens",
        type=int,
        default=120000,
        help="单批 B·L² 预算 (默认 120000; 显存紧张时调小, " "如 60000)",
    )
    ex.add_argument("--max_batch", type=int, default=64, help="单批最多序列数 (默认 64)")

    tr = sub.add_parser("train", help="训练分类头并评估")
    common(tr)
    tr.add_argument("--emb", required=True)
    tr.add_argument("--tag", required=True, help="结果标签, 建议用 vanilla / ft / lam0")
    tr.add_argument("--out_dir", required=True)
    tr.add_argument("--hidden_dim", type=int, default=256)
    tr.add_argument("--dropout", type=float, default=0.3)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--weight_decay", type=float, default=0.01)
    tr.add_argument("--epochs", type=int, default=10)
    tr.add_argument("--batch_size", type=int, default=256)
    tr.add_argument("--n_seeds", type=int, default=5)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--threshold", type=float, default=0.5)

    bl = sub.add_parser("baseline", help="手工特征基线")
    common(bl)
    bl.add_argument("--out_dir", required=True)
    bl.add_argument("--seed", type=int, default=42)
    bl.add_argument("--threshold", type=float, default=0.5)

    cp = sub.add_parser("compare", help="汇总对照表")
    cp.add_argument("--out_dir", required=True)

    dg = sub.add_parser("diagnose", help="两个模型的配对检验 + 来源/长度拆分")
    dg.add_argument("--out_dir", required=True)
    dg.add_argument("--a", default="vanilla", help="基准模型 tag")
    dg.add_argument("--b", default="ft", help="对比模型 tag")

    args = p.parse_args()
    if args.cmd == "extract":
        run_extract(args)
    elif args.cmd == "train":
        run_train(args)
    elif args.cmd == "baseline":
        run_baseline(args)
    elif args.cmd == "compare":
        run_compare(args)
    elif args.cmd == "diagnose":
        run_diagnose(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
