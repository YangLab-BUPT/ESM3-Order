import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(AA_LIST)
CHARGE_MAP = {"K": 1.0, "R": 1.0, "H": 0.5, "D": -1.0, "E": -1.0}
HYDROPHOBIC_AA = set("AILMFVWP")
HYDROPHOBICITY = {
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
TARGET_SPECIES = ["Escherichia coli", "Staphylococcus aureus", "Bacillus subtilis"]
SHORT = ["Ecoli", "Saureus", "Bsubtilis"]


def _norm_species(sp):
    parts = sp.strip().split()
    return " ".join(parts[:2]) if len(parts) >= 2 else sp.strip()


def load_triple(json_paths, min_len=5, max_len=50):

    seq_map = defaultdict(dict)
    for path in json_paths:
        if not os.path.exists(path):
            sys.exit(f"文件不存在: {path}")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            seq = (item.get("sequence") or "").strip().upper()
            if not seq or not all(c in AA_SET for c in seq):
                continue
            if len(seq) < min_len or len(seq) > max_len:
                continue
            acts = item.get("activities") or []
            for act in acts:
                sp = _norm_species(act.get("target_species") or "")
                if sp not in TARGET_SPECIES:
                    continue
                if act.get("measure") != "MIC":
                    continue
                if act.get("qualifier", "=") == ">":
                    continue
                v = act.get("value")
                if v is None:
                    continue
                try:
                    mic = float(v)
                except (TypeError, ValueError):
                    continue
                if mic <= 0:
                    continue
                seq_map[seq].setdefault(sp, []).append(math.log10(mic))

    triple = {}
    for seq, sp2vals in seq_map.items():
        if not all(sp in sp2vals for sp in TARGET_SPECIES):
            continue
        triple[seq] = [float(np.mean(sp2vals[sp])) for sp in TARGET_SPECIES]
    print(f"  三菌种精确 MIC 交集: {len(triple)} 条序列")
    return triple


def compute_features(seq):

    n = len(seq)
    cnt = Counter(seq)
    freq = [cnt.get(a, 0) / n for a in AA_LIST]

    charge = sum(CHARGE_MAP.get(a, 0) for a in seq)
    sin_s = cos_s = 0.0
    for i, a in enumerate(seq):
        th = math.radians(i * 100.0)
        h = HYDROPHOBICITY.get(a, 0.0)
        sin_s += h * math.sin(th)
        cos_s += h * math.cos(th)
    uh = math.sqrt(sin_s**2 + cos_s**2) / n
    half = max(n // 2, 1)
    nt = sum(CHARGE_MAP.get(a, 0) for a in seq[:half])
    ct = sum(CHARGE_MAP.get(a, 0) for a in seq[half:])

    extra = [
        charge,
        uh,
        sum(1 for a in seq if a in HYDROPHOBIC_AA) / n,
        sum(1 for a in seq if a in "KRH") / n,
        sum(1 for a in seq if a in "DE") / n,
        sum(HYDROPHOBICITY.get(a, 0) for a in seq) / n,
        n / 30.0,
        abs(nt - ct),
    ]
    return freq + extra


def build_classification_labels(mic_triple):

    labels = np.array([int(np.argmin(m)) for m in mic_triple], dtype=np.int64)
    return labels


def load_esm3(encoder, ft_ckpt, esm3_model, device):
    from esm.models.esm3 import ESM3
    from peft import PeftModel

    base = ESM3.from_pretrained(esm3_model, device=torch.device("cpu")).float()
    if encoder == "vanilla":
        print(f"  [vanilla] 无 LoRA")
        model = base.to(device)
    else:
        if not ft_ckpt:
            sys.exit(f"--encoder {encoder} 需要 --ft_ckpt")
        print(f"  [{encoder}] 加载 LoRA: {ft_ckpt}")
        model = PeftModel.from_pretrained(base, ft_ckpt).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, base.tokenizers.sequence


@torch.no_grad()
def extract_mean_embeddings(seqs, model, seq_tok, device, batch_size=32):

    out = []
    for i in range(0, len(seqs), batch_size):
        batch = seqs[i : i + batch_size]
        toks = []
        lens = []
        for s in batch:
            e = seq_tok.encode(s)
            toks.append(e.tolist() if hasattr(e, "tolist") else list(e))
            lens.append(len(s))
        maxlen = max(len(t) for t in toks)
        pad_id = getattr(seq_tok, "pad_token_id", 0)
        ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
        for k, t in enumerate(toks):
            ids[k, : len(t)] = torch.tensor(t, dtype=torch.long)
        emb = model(sequence_tokens=ids.to(device)).embeddings
        for k, L in enumerate(lens):
            out.append(emb[k, 1 : L + 1, :].mean(0).cpu())
        if (i // batch_size + 1) % 10 == 0:
            print(f"    batch {i // batch_size + 1}/{(len(seqs)-1)//batch_size + 1}")
    return torch.stack(out)


def run_extract(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[extract] encoder={args.encoder}  device={device}")

    print("\n[1/3] 加载三菌种交集 ...")
    triple_tr = load_triple([args.train_json])
    triple_va = load_triple([args.val_json])

    print("\n[2/3] 加载编码器 ...")
    model, seq_tok = load_esm3(args.encoder, args.ft_ckpt, args.esm3_model, device)

    print("\n[3/3] 提取 embedding ...")

    def make_split(triple, name):
        seqs = list(triple.keys())
        mics = [triple[s] for s in seqs]
        print(f"  {name}: {len(seqs)} 条")
        emb = extract_mean_embeddings(seqs, model, seq_tok, device, args.batch_size)
        return {
            "sequences": seqs,
            "mics": torch.tensor(mics, dtype=torch.float32),
            "embeddings": emb,
            "embed_dim": emb.shape[1],
        }

    tr = make_split(triple_tr, "train")
    va = make_split(triple_va, "val")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_emb)) or ".", exist_ok=True)
    torch.save(
        {"train": tr, "val": va, "encoder": args.encoder, "ft_ckpt": args.ft_ckpt}, args.out_emb
    )
    print(f"\n  已保存 {args.out_emb}")
    print(f"  train {tuple(tr['embeddings'].shape)}  " f"val {tuple(va['embeddings'].shape)}")


class TripleDataset(Dataset):
    def __init__(self, seqs, mics, features, labels):
        self.seqs = seqs
        self.mics = torch.as_tensor(mics, dtype=torch.float32)
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        return self.features[i], self.mics[i], self.labels[i]


class MultiTaskModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.3, n_classes=3):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.reg_head = nn.Linear(hidden_dim, 3)
        self.cls_head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        h = self.backbone(x)
        return self.reg_head(h), self.cls_head(h)

    def forward(self, x):
        h = self.backbone(x)
        return self.reg_head(h), self.cls_head(h)


def spearman_np(x, y):
    n = len(x)
    if n < 3:
        return float("nan")
    rx = np.argsort(np.argsort(np.asarray(x))).astype(float)
    ry = np.argsort(np.argsort(np.asarray(y))).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt((rx**2).sum() * (ry**2).sum())
    return 0.0 if den < 1e-12 else float((rx * ry).sum() / den)


def kendall_tau_3(rank_a, rank_b):

    conc = disc = 0
    for i in range(3):
        for j in range(i + 1, 3):
            s = (rank_a[i] - rank_a[j]) * (rank_b[i] - rank_b[j])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    den = conc + disc
    return (conc - disc) / den if den else 0.0


def per_seq_tau(pred, true):

    out = []
    for p, t in zip(pred, true):
        pr = np.argsort(np.argsort(p))
        tr = np.argsort(np.argsort(t))
        out.append(kendall_tau_3(pr, tr))
    return np.asarray(out)


def bootstrap_ci(x, n_boot=2000, seed=0):

    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compute_classification_metrics(pred, true, n_classes=3):
    tp = [0] * n_classes
    fp = [0] * n_classes
    fn = [0] * n_classes
    tn = [0] * n_classes
    for p, t in zip(pred, true):
        for k in range(n_classes):
            if p == k and t == k:
                tp[k] += 1
            elif p == k and t != k:
                fp[k] += 1
            elif p != k and t == k:
                fn[k] += 1
            else:
                tn[k] += 1
    f1s = []
    for k in range(n_classes):
        prec = tp[k] / max(tp[k] + fp[k], 1)
        rec = tp[k] / max(tp[k] + fn[k], 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        f1s.append(f1)
    macro_f1 = float(np.mean(f1s))

    acc = np.mean(np.asarray(pred) == np.asarray(true))
    recalls = [tp[k] / max(tp[k] + fn[k], 1) for k in range(n_classes)]
    balanced_acc = float(np.mean(recalls))

    n = len(true)
    correct = sum(tp)
    s = correct * n - sum((tp[k] + fp[k]) * (tp[k] + fn[k]) for k in range(n_classes))
    den = math.sqrt(
        max(n**2 - sum((tp[k] + fn[k]) ** 2 for k in range(n_classes)), 1e-12)
        * max(n**2 - sum((tp[k] + fp[k]) ** 2 for k in range(n_classes)), 1e-12)
    )
    mcc = s / den if den > 0 else 0.0

    conf = np.zeros((n_classes, n_classes), dtype=int)
    for p, t in zip(pred, true):
        conf[t, p] += 1
    return {
        "macro_f1": macro_f1,
        "balanced_acc": balanced_acc,
        "mcc": float(mcc),
        "confusion": conf.tolist(),
        "per_class_f1": f1s,
    }


def evaluate_model(model, loader, device):
    model.eval()
    all_reg, all_cls, all_true_mic, all_true_cls = [], [], [], []
    with torch.no_grad():
        for x, mics, labels in loader:
            x = x.to(device)
            reg, cls = model(x)
            all_reg.append(reg.cpu().numpy())
            all_cls.append(cls.argmax(-1).cpu().numpy())
            all_true_mic.append(mics.numpy())
            all_true_cls.append(labels.numpy())
    reg = np.concatenate(all_reg)
    pred_cls = np.concatenate(all_cls)
    true_mic = np.concatenate(all_true_mic)
    true_cls = np.concatenate(all_true_cls)

    mae_per = np.abs(reg - true_mic).mean(0)
    within2 = (np.abs(reg - true_mic) <= math.log10(2)).mean(0)
    within4 = (np.abs(reg - true_mic) <= math.log10(4)).mean(0)
    sp_per = [spearman_np(reg[:, k], true_mic[:, k]) for k in range(3)]

    cls_m = compute_classification_metrics(pred_cls, true_cls)

    tau = per_seq_tau(reg, true_mic)

    gap = np.sort(true_mic, axis=1)
    gap_min_second = gap[:, 1] - gap[:, 0]
    bins = {
        "easy": gap_min_second > 0.6,
        "medium": (gap_min_second > 0.3) & (gap_min_second <= 0.6),
        "hard": gap_min_second <= 0.3,
    }
    bin_stats = {}
    for name, mask in bins.items():
        if mask.sum() == 0:
            continue
        mae_avg = np.abs(reg[mask] - true_mic[mask]).mean()
        acc = float((pred_cls[mask] == true_cls[mask]).mean())
        bin_stats[name] = {"n": int(mask.sum()), "mae_avg": float(mae_avg), "acc": acc}

    return {
        "regression": {
            "mae": {SHORT[k]: float(mae_per[k]) for k in range(3)},
            "mae_avg": float(mae_per.mean()),
            "within_2fold": {SHORT[k]: float(within2[k]) for k in range(3)},
            "within_4fold": {SHORT[k]: float(within4[k]) for k in range(3)},
            "spearman": {SHORT[k]: float(sp_per[k]) for k in range(3)},
        },
        "classification": cls_m,
        "per_seq_tau": {
            "mean": float(tau.mean()),
            "frac_positive": float((tau > 0).mean()),
            "frac_full_agree": float((tau == 1.0).mean()),
            "frac_full_disagree": float((tau == -1.0).mean()),
        },
        "hardness_bins": bin_stats,
        "_arrays": {
            "reg": reg,
            "true_mic": true_mic,
            "pred_cls": pred_cls,
            "true_cls": true_cls,
            "mae_per_sample": np.abs(reg - true_mic).mean(1),
            "per_seq_tau": tau,
        },
    }


def _build_inputs(split, mode, emb_tag):

    seqs = split["sequences"]
    if mode == "esm":
        feats = split["embeddings"].numpy()
    else:
        feats = np.array([compute_features(s) for s in seqs], dtype=np.float32)
    mics = split["mics"].numpy()
    labels = np.array([int(np.argmin(m)) for m in mics])
    return seqs, feats, mics, labels


def _standardize(train_x, val_x):
    mu = train_x.mean(0, keepdims=True)
    sd = train_x.std(0, keepdims=True) + 1e-6
    return (train_x - mu) / sd, (val_x - mu) / sd


def train_one(train_ds, val_ds, input_dim, args, device, seed=42):
    torch.manual_seed(seed)
    model = MultiTaskModel(input_dim, args.hidden_dim, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    tr_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    best_state, best_val = None, float("inf")
    patience = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for x, mics, labels in tr_loader:
            x = x.to(device)
            mics = mics.to(device)
            labels = labels.to(device)
            reg, cls = model(x)
            loss_reg = F.mse_loss(reg, mics)
            loss_cls = F.cross_entropy(cls, labels)
            loss = loss_reg + args.lambda_cls * loss_cls
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(labels)
            n += len(labels)

        model.eval()
        vl = 0.0
        vn = 0
        with torch.no_grad():
            for x, mics, labels in va_loader:
                x = x.to(device)
                mics = mics.to(device)
                labels = labels.to(device)
                reg, cls = model(x)
                vl += (
                    F.mse_loss(reg, mics) + args.lambda_cls * F.cross_entropy(cls, labels)
                ).item() * len(labels)
                vn += len(labels)
        vl /= max(vn, 1)
        if vl < best_val - 1e-5:
            best_val = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                break

    model.load_state_dict(best_state)
    return model


def run_train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"\n[train] tag={args.tag}  device={device}")
    if args.tag == "comp":
        triple_tr = load_triple([args.train_json])
        triple_va = load_triple([args.val_json])
        split_tr = {
            "sequences": list(triple_tr.keys()),
            "mics": torch.tensor([triple_tr[s] for s in triple_tr], dtype=torch.float32),
        }
        split_va = {
            "sequences": list(triple_va.keys()),
            "mics": torch.tensor([triple_va[s] for s in triple_va], dtype=torch.float32),
        }
        mode = "comp"
    else:
        if not args.emb:
            sys.exit("非 comp 模式需要 --emb")
        blob = torch.load(args.emb, weights_only=False)
        split_tr = blob["train"]
        split_va = blob["val"]
        mode = "esm"

    seqs_tr, x_tr, y_tr, cls_tr = _build_inputs(split_tr, mode, args.tag)
    seqs_va, x_va, y_va, cls_va = _build_inputs(split_va, mode, args.tag)
    x_tr, x_va = _standardize(x_tr, x_va)
    input_dim = x_tr.shape[1]
    print(f"  train={len(seqs_tr)}, val={len(seqs_va)}, input_dim={input_dim}")
    print(f"  最敏感菌种分布 (train): {Counter(cls_tr.tolist())}")

    from sklearn.model_selection import KFold

    kf = KFold(n_splits=args.cv_folds, shuffle=True, random_state=42)
    cv_metrics = []
    for k, (idx_tr, idx_va) in enumerate(kf.split(x_tr)):
        tr_ds = TripleDataset(
            [seqs_tr[i] for i in idx_tr], y_tr[idx_tr], x_tr[idx_tr], cls_tr[idx_tr]
        )
        va_ds = TripleDataset(
            [seqs_tr[i] for i in idx_va], y_tr[idx_va], x_tr[idx_va], cls_tr[idx_va]
        )
        model = train_one(tr_ds, va_ds, input_dim, args, device, seed=42 + k)
        m = evaluate_model(model, DataLoader(va_ds, batch_size=256), device)
        m.pop("_arrays")
        cv_metrics.append(m)
        print(
            f"    fold {k+1}: MAE_avg={m['regression']['mae_avg']:.4f}  "
            f"macro-F1={m['classification']['macro_f1']:.4f}"
        )

    def agg(keypath, sub=None):
        vals = []
        for m in cv_metrics:
            v = m
            for k in keypath:
                v = v[k]
            if sub is not None:
                v = v[sub]
            vals.append(v)
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    cv_summary = {
        "mae_avg": agg(["regression", "mae_avg"]),
        "macro_f1": agg(["classification", "macro_f1"]),
        "mcc": agg(["classification", "mcc"]),
        "balanced_acc": agg(["classification", "balanced_acc"]),
        "per_seq_tau_mean": agg(["per_seq_tau", "mean"]),
    }

    tr_ds = TripleDataset(seqs_tr, y_tr, x_tr, cls_tr)
    va_ds = TripleDataset(seqs_va, y_va, x_va, cls_va)
    model = train_one(tr_ds, va_ds, input_dim, args, device, seed=42)
    final = evaluate_model(model, DataLoader(va_ds, batch_size=256), device)
    arrays = final.pop("_arrays")

    np.savez(
        os.path.join(args.out_dir, f"arrays_{args.tag}.npz"),
        mae_per_sample=arrays["mae_per_sample"],
        per_seq_tau=arrays["per_seq_tau"],
        pred_cls=arrays["pred_cls"],
        true_cls=arrays["true_cls"],
        reg=arrays["reg"],
        true_mic=arrays["true_mic"],
        seqs=np.array(seqs_va, dtype=object),
    )

    out = {
        "tag": args.tag,
        "encoder": mode,
        "input_dim": input_dim,
        "n_train": len(seqs_tr),
        "n_val": len(seqs_va),
        "cv_summary": cv_summary,
        "val": final,
        "config": {
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "lambda_cls": args.lambda_cls,
            "cv_folds": args.cv_folds,
        },
    }
    path = os.path.join(args.out_dir, f"result_{args.tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n  已保存 {path}")
    print(
        f"  CV  MAE_avg={cv_summary['mae_avg']['mean']:.4f}"
        f"±{cv_summary['mae_avg']['std']:.4f}  "
        f"macro-F1={cv_summary['macro_f1']['mean']:.4f}"
        f"±{cv_summary['macro_f1']['std']:.4f}"
    )
    print(
        f"  Val MAE_avg={final['regression']['mae_avg']:.4f}  "
        f"macro-F1={final['classification']['macro_f1']:.4f}  "
        f"tau={final['per_seq_tau']['mean']:.3f}"
    )


def run_compare(args):
    import glob

    files = sorted(glob.glob(os.path.join(args.out_dir, "result_*.json")))
    if not files:
        sys.exit(f"{args.out_dir} 下没有 result_*.json")
    res = {}
    for p in files:
        with open(p) as f:
            d = json.load(f)
        res[d["tag"]] = d

    order = [t for t in ["comp", "vanilla", "mlm", "ft"] if t in res]
    order += [t for t in res if t not in order]

    print("\n" + "=" * 110)
    print(" 三菌种多任务 MIC 预测")
    print("=" * 110)
    print(
        f" {'tag':<10s} {'MAE_avg':>18s} {'Within2fold':>15s} "
        f"{'Spearman':>18s} {'macro-F1':>18s} {'MCC':>18s}"
    )
    print(" " + "-" * 108)

    def fmt(d, scale=1.0):
        return f"{d['mean']*scale:.3f}±{d['std']*scale:.3f}"

    for t in order:
        r = res[t]
        cv = r["cv_summary"]
        w2 = np.mean(list(r["val"]["regression"]["within_2fold"].values()))
        sp = np.mean(list(r["val"]["regression"]["spearman"].values()))
        print(
            f" {t:<10s} {fmt(cv['mae_avg']):>18s} "
            f"{w2:>15.3f} {sp:>18.3f} "
            f"{fmt(cv['macro_f1']):>18s} {fmt(cv['mcc']):>18s}"
        )

    print("\n" + "=" * 110)
    print(" 菌种选择性（per-sequence Kendall tau）与困难样本分箱")
    print("=" * 110)
    for t in order:
        v = res[t]["val"]
        tau = v["per_seq_tau"]
        bins = v["hardness_bins"]
        print(f"\n {t}:")
        print(
            f"   per-seq tau  mean={tau['mean']:.3f}  "
            f"frac>0={tau['frac_positive']:.2%}  "
            f"完全一致={tau['frac_full_agree']:.2%}"
        )
        for b in ["easy", "medium", "hard"]:
            if b in bins:
                d = bins[b]
                print(
                    f"   {b:<7s} n={d['n']:>4d}  "
                    f"MAE_avg={d['mae_avg']:.3f}  acc={d['acc']:.3f}"
                )

    def _load(tag):
        path = os.path.join(args.out_dir, f"arrays_{tag}.npz")
        if not os.path.exists(path):
            return None
        return np.load(path, allow_pickle=True)

    def _gap_bins(true_mic):

        gap = np.sort(true_mic, axis=1)
        gap_min_second = gap[:, 1] - gap[:, 0]
        return {
            "easy": gap_min_second > 0.6,
            "medium": (gap_min_second > 0.3) & (gap_min_second <= 0.6),
            "hard": gap_min_second <= 0.3,
            "all": np.ones(len(gap_min_second), dtype=bool),
        }

    def _report_delta(tag_a, tag_b):

        A = _load(tag_a)
        B = _load(tag_b)
        if A is None or B is None:
            print(f"\n  ⚠ 缺少 arrays_{tag_a}.npz 或 arrays_{tag_b}.npz，跳过")
            return False
        if not np.array_equal(A["seqs"], B["seqs"]):
            print(f"\n  ⚠ {tag_a} 与 {tag_b} 的 val 序列不一致，跳过")
            return False

        delta = A["mae_per_sample"] - B["mae_per_sample"]
        bins = _gap_bins(A["true_mic"])

        print(f"\n {'='*78}")
        print(f" ΔMAE ({tag_a} − {tag_b})   [负值 = {tag_a} 更好]")
        print(f" {'='*78}")
        print(f" {'bin':<8s} {'n':>5s} {'ΔMAE':>10s} {'95% CI':>24s} {'显著':>6s}")
        print(" " + "-" * 76)

        for name in ["all", "easy", "medium", "hard"]:
            mask = bins[name]
            if mask.sum() == 0:
                continue
            d = delta[mask]
            mean, lo, hi = bootstrap_ci(d)
            if hi < 0:
                sig = "是(F-)"
            elif lo > 0:
                sig = "是(F+)"
            else:
                sig = "否"
            print(
                f" {name:<8s} {int(mask.sum()):>5d} {mean:>+10.4f} "
                f"[{lo:+.4f}, {hi:+.4f}]".rjust(24) + f" {sig:>6s}"
            )

        mean_all, lo_all, hi_all = bootstrap_ci(delta)
        if hi_all < 0:
            print(f"  → {tag_a} 整体显著优于 {tag_b}  (Δ={mean_all:+.4f})")
        elif lo_all > 0:
            print(f"  → {tag_a} 整体显著劣于 {tag_b}  (Δ={mean_all:+.4f})")
        else:
            print(f"  → 整体差异不显著  (Δ={mean_all:+.4f})")
        return True

    print("\n" + "=" * 110)
    print(" 配对 ΔMAE（FT 相对各基线，逐样本配对 bootstrap）")
    print("=" * 110)
    if "ft" not in res:
        print("  ⚠ 缺少 ft 结果，跳过")
    else:
        for other in ["comp", "mlm", "vanilla"]:
            if other in res:
                _report_delta("ft", other)
            else:
                print(f"\n  ⚠ 缺少 {other} 结果，跳过 FT − {other}")

    if "vanilla" in res and "mlm" in res:
        print("\n" + "=" * 110)
        print(" 补充对照：MLM 相对 vanilla")
        print("=" * 110)
        _report_delta("mlm", "vanilla")


def _binned_delta(args, tag_a, tag_b):

    import numpy as np

    A = np.load(os.path.join(args.out_dir, f"arrays_{tag_a}.npz"), allow_pickle=True)
    B = np.load(os.path.join(args.out_dir, f"arrays_{tag_b}.npz"), allow_pickle=True)
    if not np.array_equal(A["seqs"], B["seqs"]):
        print(f"  ⚠ {tag_a} 与 {tag_b} 的 val 序列不一致，跳过分箱")
        return
    true_mic = A["true_mic"]
    gap = np.sort(true_mic, axis=1)
    gap_min_second = gap[:, 1] - gap[:, 0]
    bins = {
        "easy": gap_min_second > 0.6,
        "medium": (gap_min_second > 0.3) & (gap_min_second <= 0.6),
        "hard": gap_min_second <= 0.3,
        "all": np.ones(len(gap_min_second), dtype=bool),
    }
    delta = A["mae_per_sample"] - B["mae_per_sample"]
    print(f"\n ΔMAE ({tag_a} − {tag_b}) 按困难度分箱")
    print(f" {'bin':<8s} {'n':>5s} {'ΔMAE':>9s} {'95% CI':>22s} {'显著':>6s}")
    for name, mask in bins.items():
        if mask.sum() == 0:
            continue
        d = delta[mask]
        mean, lo, hi = bootstrap_ci(d)
        sig = "是" if (hi < 0 or lo > 0) else "否"
        print(
            f" {name:<8s} {int(mask.sum()):>5d} {mean:>+9.4f} "
            f"[{lo:+.4f}, {hi:+.4f}]".rjust(22) + f" {sig:>6s}"
        )


def main():
    p = argparse.ArgumentParser(description="三菌种 MIC 多任务预测")
    sub = p.add_subparsers(dest="cmd")

    ex = sub.add_parser("extract")
    ex.add_argument("--encoder", choices=["vanilla", "mlm", "ft"], required=True)
    ex.add_argument("--ft_ckpt", default=None)
    ex.add_argument("--esm3_model", default="esm3_sm_open_v1")
    ex.add_argument("--train_json", default="data/dbaasp/dbaasp_amp_train.json")
    ex.add_argument("--val_json", required=True)
    ex.add_argument("--out_emb", required=True)
    ex.add_argument("--batch_size", type=int, default=32)

    tr = sub.add_parser("train")
    tr.add_argument("--tag", required=True, help="vanilla / mlm / ft / comp")
    tr.add_argument("--emb", default=None, help="comp 模式可省略")
    tr.add_argument("--train_json", default=None)
    tr.add_argument("--val_json", default=None)
    tr.add_argument("--out_dir", required=True)
    tr.add_argument("--hidden_dim", type=int, default=256)
    tr.add_argument("--dropout", type=float, default=0.3)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--weight_decay", type=float, default=0.01)
    tr.add_argument("--epochs", type=int, default=200)
    tr.add_argument("--patience", type=int, default=20)
    tr.add_argument("--batch_size", type=int, default=128)
    tr.add_argument("--lambda_cls", type=float, default=1.0)
    tr.add_argument("--cv_folds", type=int, default=5)

    cp = sub.add_parser("compare")
    cp.add_argument("--out_dir", required=True)

    args = p.parse_args()
    if args.cmd == "extract":
        run_extract(args)
    elif args.cmd == "train":
        run_train(args)
    elif args.cmd == "compare":
        run_compare(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
