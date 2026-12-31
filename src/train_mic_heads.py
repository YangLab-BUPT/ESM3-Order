import argparse, json, hashlib, sys, random, statistics
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
import mic_multitask as m
from mic_units import curate, write_csv, SPECIES

ROOT = Path("data/species")
DATA = Path("data/dbaasp")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def extract(tag):
    from species_tools import extract_stable_embeddings

    triple = torch.load(ROOT / "curated_triples.pt", weights_only=False)
    paths = {"ft": "weights/esm3_order", "mlm": "weights/distribution_only", "vanilla": None}
    model, tok = m.load_esm3(
        "vanilla" if tag == "vanilla" else "ft", paths[tag], "esm3_sm_open_v1", "cuda"
    )
    blob = dict(
        encoder=tag, ft_ckpt=paths[tag], embedding_policy="exact-length batches without padding"
    )
    for split in ["train", "val"]:
        seqs = list(triple[split])
        emb = extract_stable_embeddings(seqs, model, tok)
        blob[split] = dict(sequences=seqs, embeddings=emb)
    torch.save(blob, ROOT / f"embeddings_{tag}.pt")
    print("Saved stable embeddings", tag, flush=True)


def prep():
    allrows = []
    audit = []
    triples = {}
    for split, name in [("train", "dbaasp_amp_train.json"), ("val", "dbaasp_amp_val.json")]:
        t, rr, aa = curate(DATA / name, split)
        triples[split] = t
        allrows += rr
        audit += aa
    overlap = set(triples["train"]) & set(triples["val"])
    if overlap:
        raise ValueError(f"Train/validation overlap: {len(overlap)}")
    write_csv(ROOT / "csv/mic_unit_records.csv", allrows)
    write_csv(ROOT / "csv/mic_unit_audit.csv", audit)
    rows = []
    for split, t in triples.items():
        for seq, yy in t.items():
            rows.append(
                dict(
                    split=split,
                    sequence=seq,
                    logMIC_Ecoli=yy[0],
                    logMIC_Saureus=yy[1],
                    logMIC_Bsubtilis=yy[2],
                    lowest_MIC_class=int(np.argmin(yy)),
                    tied_minimum=int(sum(abs(v - min(yy)) < 1e-8 for v in yy) > 1),
                )
            )
    write_csv(ROOT / "csv/curated_triples.csv", rows)
    torch.save(triples, ROOT / "curated_triples.pt")
    print({s: len(v) for s, v in triples.items()}, flush=True)


def fit(x, y, xt, yt, seed, epochs=200, patience=20, fixed=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = m.MultiTaskModel(x.shape[1], 256, 0.3).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    tx = torch.tensor(x, dtype=torch.float32, device="cuda")
    ty = torch.tensor(y, dtype=torch.float32, device="cuda")
    tc = ty.argmin(-1)
    vx = torch.tensor(xt, dtype=torch.float32, device="cuda")
    vy = torch.tensor(yt, dtype=torch.float32, device="cuda")
    vc = vy.argmin(-1)
    best = float("inf")
    state = None
    best_ep = 0
    wait = 0
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x))
        for b in range(0, len(x), 128):
            ii = torch.tensor(order[b : b + 128], device="cuda")
            reg, cl = model(tx[ii])
            loss = torch.nn.functional.mse_loss(
                reg, ty[ii]
            ) + torch.nn.functional.cross_entropy(cl, tc[ii])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if fixed:
            continue
        model.eval()
        with torch.no_grad():
            reg, cl = model(vx)
            vl = (
                torch.nn.functional.mse_loss(reg, vy)
                + torch.nn.functional.cross_entropy(cl, vc)
            ).item()
        if vl < best - 1e-5:
            best = vl
            best_ep = ep
            wait = 0
            state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= patience:
            break
    if not fixed:
        model.load_state_dict(state)
    model.eval()
    return model, (epochs if fixed else best_ep)


def train(tag):
    triple = torch.load(ROOT / "curated_triples.pt", weights_only=False)
    cache = None
    if tag != "comp":
        cache = torch.load(
            ROOT / f"embeddings_{tag}.pt", map_location="cpu", weights_only=False
        )
    arrays = {}
    seqs = {}
    for split in ["train", "val"]:
        seqs[split] = list(triple[split])
        ys = np.array([triple[split][s] for s in seqs[split]], dtype=np.float32)
        if cache:
            mapping = {
                s: cache[split]["embeddings"][i].numpy()
                for i, s in enumerate(cache[split]["sequences"])
            }
            if any(s not in mapping for s in seqs[split]):
                raise ValueError("Missing cached sequence")
            xs = np.stack([mapping[s] for s in seqs[split]])
        else:
            xs = np.array([m.compute_features(s) for s in seqs[split]], dtype=np.float32)
        arrays[split] = (xs, ys)
    x, y = arrays["train"]
    xv, yv = arrays["val"]
    cv = []
    epochs = []
    for fold, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=42).split(x)):
        mu = x[tr].mean(0)
        sd = x[tr].std(0) + 1e-6
        head, ep = fit((x[tr] - mu) / sd, y[tr], (x[va] - mu) / sd, y[va], 42 + fold)
        ds = m.TripleDataset(
            [seqs["train"][i] for i in va], y[va], (x[va] - mu) / sd, y[va].argmin(-1)
        )
        met = m.evaluate_model(head, DataLoader(ds, batch_size=256), "cuda")
        met.pop("_arrays")
        cv.append(
            dict(
                tag=tag,
                fold=fold,
                best_epoch=ep,
                mae=met["regression"]["mae_avg"],
                macro_f1=met["classification"]["macro_f1"],
                tau=met["per_seq_tau"]["mean"],
            )
        )
        epochs.append(ep)
        print(tag, fold, cv[-1], flush=True)
    chosen = max(1, round(statistics.median(epochs)))
    mu = x.mean(0)
    sd = x.std(0) + 1e-6
    head, _ = fit((x - mu) / sd, y, (x - mu) / sd, y, 42, epochs=chosen, fixed=True)
    ds = m.TripleDataset(seqs["val"], yv, (xv - mu) / sd, yv.argmin(-1))
    met = m.evaluate_model(head, DataLoader(ds, batch_size=256), "cuda")
    ar = met.pop("_arrays")
    out = Path("weights/heads")
    out.mkdir(exist_ok=True)
    ck = dict(
        state_dict={k: v.cpu() for k, v in head.state_dict().items()},
        mean=torch.tensor(mu),
        std=torch.tensor(sd),
        input_dim=x.shape[1],
        hidden_dim=256,
        dropout=0.3,
        species=SPECIES,
        tag=tag,
        encoder=cache.get("encoder") if cache else "comp",
        ft_ckpt=cache.get("ft_ckpt") if cache else None,
        selected_epochs=chosen,
        units="uM",
        curation="exact raw numbers only; all censoring excluded; mass concentration converted assuming unmodified sequence",
        epoch_selection="median best epoch from 5-fold internal train CV; external validation not used for epoch selection",
        label_policy="argmin logMIC; exact ties first species, retained to match original task; not a hard agent gate",
        embedding_policy="exact-length batches without padding",
    )
    if ck["ft_ckpt"]:
        ck["encoder_sha256"] = sha(Path(ck["ft_ckpt"]) / "adapter_model.safetensors")
    torch.save(ck, out / f"{tag}_multitask.pt")
    write_csv(ROOT / f"csv/head_cv_{tag}.csv", cv)
    rr = []
    for sp in ["Ecoli", "Saureus", "Bsubtilis"]:
        rr.append(
            dict(
                tag=tag,
                split="heldout_validation",
                metric="MAE_log10_uM_" + sp,
                value=met["regression"]["mae"][sp],
                n=len(yv),
            )
        )
    for metric, val in [
        ("MAE_log10_uM", met["regression"]["mae_avg"]),
        ("macro_f1", met["classification"]["macro_f1"]),
        ("MCC", met["classification"]["mcc"]),
        ("tau", met["per_seq_tau"]["mean"]),
        ("full_rank_agreement", met["per_seq_tau"]["frac_full_agree"]),
    ]:
        rr.append(
            dict(tag=tag, split="heldout_validation", metric=metric, value=val, n=len(yv))
        )
    write_csv(ROOT / f"csv/head_validation_{tag}.csv", rr)
    records = []
    for i, s in enumerate(seqs["val"]):
        records.append(
            dict(
                tag=tag,
                sequence=s,
                true_Ecoli=float(yv[i, 0]),
                true_Saureus=float(yv[i, 1]),
                true_Bsubtilis=float(yv[i, 2]),
                pred_Ecoli=float(ar["reg"][i, 0]),
                pred_Saureus=float(ar["reg"][i, 1]),
                pred_Bsubtilis=float(ar["reg"][i, 2]),
                pred_class=int(ar["pred_cls"][i]),
                true_class=int(ar["true_cls"][i]),
            )
        )
    write_csv(ROOT / f"csv/head_predictions_{tag}.csv", records)
    print(
        "SAVED",
        tag,
        "epochs",
        chosen,
        "validation_MAE",
        met["regression"]["mae_avg"],
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "extract", "train"])
    ap.add_argument("--tag", choices=["ft", "vanilla", "mlm", "comp"])
    a = ap.parse_args()
    if a.command == "prepare":
        prep()
    elif a.command == "extract":
        extract(a.tag)
    else:
        train(a.tag)
