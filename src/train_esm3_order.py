import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import random
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.amp import autocast, GradScaler
from esm.models.esm3 import ESM3
from peft import PeftModel, LoraConfig, get_peft_model
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score
from collections import Counter
import warnings

warnings.filterwarnings("ignore")

from contrastive import (
    build_families,
    AnalogSampler,
    compute_contrastive,
    compute_embedding_anchor,
)

MODEL_NAME = "esm3_sm_open_v1"
SAVE_DIR = "outputs/training"

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "out_proj"]

AMP_TRAIN_JSON = "data/dbaasp/dbaasp_amp_train.json"
AMP_VAL_JSON = "data/dbaasp/dbaasp_amp_val.json"

CLS_TRAIN_JSON = "data/classification/amp_cls_train.json"
CLS_VAL_JSON = "data/classification/amp_cls_val.json"

MICROBE_EVAL_JSON = os.getenv("MICROBE_EVAL_JSON", "")

BATCH_SIZE = 4
CLS_BATCH_SIZE = 8
GRAD_ACC = 16
LR = 2e-5
WARMUP_STEPS = 100
EPOCHS = 40
MAX_LEN = 128

CLS_WEIGHT = 0.5
CLS_WARMUP_EPOCHS = 3
CLS_HIDDEN_DIM = 256
CLS_DROPOUT = 0.2

KL_WEIGHT = 1.0
KL_WARMUP_EPOCHS = 0

CONTRAST_WEIGHT = 1.0
CONTRAST_WARMUP_EPOCHS = 0
CONTRAST_MARGIN = 0.5
CONTRAST_MARGIN_TRIPLET = 0.30
CONTRAST_MARGIN_REAL = 0.15
CTR_W_HINGE = 1.0
CTR_W_TRIPLET = 1.0
CTR_W_REAL = 1.0
CONTRAST_N_SHUFFLE = 1

ANCHOR_WEIGHT = 0.5

FAMILY_THRESHOLD = 0.7

MASK_PROB_START = 0.15
MASK_PROB_END = 0.60
MASK_CURRICULUM_WARMUP_EPOCHS = 5

EVAL_MASK_PROBS = [0.15, 0.30, 0.50, 0.70]
EVAL_PRIMARY_MASK_PROB = 0.30
EVAL_EVERY = 1
EVAL_N_REAL = 300
EVAL_N_SHUFFLE = 10
EVAL_N_VAL_SEQ = 300

GEN_MONITOR_N = 50
GEN_MONITOR_LEN = 20

PATIENCE = 7
MIN_DELTA = 0.003

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

AA_SET = set("ACDEFGHIKLMNPQRSTVWY")
AA_LIST = sorted(AA_SET)

AMP_AA_FREQ = {
    "A": 0.0707,
    "C": 0.0352,
    "D": 0.0177,
    "E": 0.0209,
    "F": 0.0482,
    "G": 0.0777,
    "H": 0.0206,
    "I": 0.0665,
    "K": 0.1460,
    "L": 0.1103,
    "M": 0.0096,
    "N": 0.0270,
    "P": 0.0414,
    "Q": 0.0230,
    "R": 0.1003,
    "S": 0.0396,
    "T": 0.0284,
    "V": 0.0550,
    "W": 0.0402,
    "Y": 0.0216,
}


def setup_logger(save_dir, rank=0):
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger("esm3_order")
    logger.setLevel(logging.INFO if rank == 0 else logging.WARNING)
    logger.handlers.clear()
    if rank == 0:
        fh = logging.FileHandler(os.path.join(save_dir, "training.log"), mode="a")
        fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(fh)
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(ch)
    return logger


def build_aa_token_map(seq_tokenizer):
    tok_to_aa = {}
    aa_to_tok = {}
    for aa in AA_SET:
        enc = seq_tokenizer.encode(aa)
        if isinstance(enc, torch.Tensor):
            enc = enc.tolist()
        if len(enc) >= 3:
            tid = enc[1]
            tok_to_aa[tid] = aa
            aa_to_tok[aa] = tid
    return tok_to_aa, aa_to_tok


def build_target_aa_distribution(aa_to_tok, vocab_size, device):
    target = torch.zeros(vocab_size, device=device)
    for aa, tid in aa_to_tok.items():
        target[tid] = AMP_AA_FREQ.get(aa, 0.01)
    return target / target.sum()


class AMPDataset(Dataset):
    def __init__(
        self,
        json_path,
        seq_tokenizer,
        max_len=128,
        family_threshold=FAMILY_THRESHOLD,
        seed=SEED,
        verbose=True,
    ):
        self.seq_tok = seq_tokenizer
        self.max_len = max_len

        with open(json_path, "r") as f:
            data = json.load(f)

        self.data = []
        for item in data:
            seq = item.get("sequence", "")
            if 5 <= len(seq) <= 100 and all(c in "ACDEFGHIKLMNPQRSTVWY" for c in seq):
                self.data.append(item)

        if verbose:
            print(f"  AMPDataset (MLM): {len(self.data)} seqs (from {json_path})")

        self.seqs = [d["sequence"] for d in self.data]
        self.families = build_families(self.seqs, family_threshold)
        self.analog_sampler = AnalogSampler(self.seqs, self.families, seed=seed)
        if verbose:
            print(f"  类似物: {self.analog_sampler.stats()}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = self.data[idx]["sequence"]
        seq_tokens = self.seq_tok.encode(seq)
        if isinstance(seq_tokens, torch.Tensor):
            seq_tokens = seq_tokens[: self.max_len]
        else:
            seq_tokens = torch.tensor(seq_tokens[: self.max_len], dtype=torch.long)

        analog_seq, _ = self.analog_sampler.sample(idx)
        a_tok = self.seq_tok.encode(analog_seq)
        if isinstance(a_tok, torch.Tensor):
            a_tok = a_tok.tolist()
        return seq_tokens, list(a_tok[: self.max_len])


class ClassificationDataset(Dataset):
    def __init__(self, json_path, seq_tokenizer, max_len=128):
        self.seq_tok = seq_tokenizer
        self.max_len = max_len

        with open(json_path, "r") as f:
            data = json.load(f)

        self.data = []
        for item in data:
            seq = item.get("sequence", "")
            if 5 <= len(seq) <= 100 and all(c in "ACDEFGHIKLMNPQRSTVWY" for c in seq):
                self.data.append(item)

        n_pos = sum(1 for d in self.data if d["label"] == 1)
        n_neg = len(self.data) - n_pos
        print(
            f"  ClassificationDataset: {len(self.data)} seqs "
            f"(AMP={n_pos}, non-AMP={n_neg}) from {json_path}"
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        seq_tokens = self.seq_tok.encode(item["sequence"])
        if isinstance(seq_tokens, torch.Tensor):
            seq_tokens = seq_tokens[: self.max_len]
        else:
            seq_tokens = torch.tensor(seq_tokens[: self.max_len], dtype=torch.long)
        return seq_tokens, item["label"]


def collate_amp(batch):

    seqs = [b[0] for b in batch]
    analogs = [b[1] for b in batch]
    max_len = max(len(s) for s in seqs)
    b_seq = torch.zeros(len(seqs), max_len, dtype=torch.long)
    lengths = torch.zeros(len(seqs), dtype=torch.long)
    for i, s in enumerate(seqs):
        L = len(s)
        b_seq[i, :L] = s
        lengths[i] = L
    return b_seq, lengths, analogs


def collate_cls(batch):
    tokens_list = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.float)

    max_len = max(len(s) for s in tokens_list)
    b_seq = torch.zeros(len(batch), max_len, dtype=torch.long)
    attention_mask = torch.zeros(len(batch), max_len, dtype=torch.long)
    for i, s in enumerate(tokens_list):
        L = len(s)
        b_seq[i, :L] = s
        attention_mask[i, :L] = 1
    return b_seq, attention_mask, labels


class AMPClassificationHead(nn.Module):
    def __init__(self, input_dim=1536, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, hidden_states, attention_mask):
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        pooled = F.normalize(pooled, p=2, dim=-1)
        pooled = self.norm(pooled)
        return self.net(pooled).squeeze(-1)


def compute_kl_from_base(finetuned_logits, frozen_logits, mask_positions, aa_token_ids):
    ft_masked = finetuned_logits[mask_positions]
    fr_masked = frozen_logits[mask_positions]
    if ft_masked.shape[0] == 0:
        return torch.tensor(0.0, device=finetuned_logits.device)

    aa_ids = torch.tensor(aa_token_ids, device=finetuned_logits.device, dtype=torch.long)
    ft_log_probs = F.log_softmax(ft_masked[:, aa_ids], dim=-1)
    fr_probs = F.softmax(fr_masked[:, aa_ids], dim=-1).detach()
    return F.kl_div(ft_log_probs, fr_probs, reduction="batchmean")


def get_mask_prob(
    epoch,
    total_epochs,
    start=MASK_PROB_START,
    end=MASK_PROB_END,
    warmup_epochs=MASK_CURRICULUM_WARMUP_EPOCHS,
):
    if epoch <= warmup_epochs:
        return start
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return start + (end - start) * min(1.0, progress)


def get_cls_weight(epoch, max_weight=CLS_WEIGHT, warmup_epochs=CLS_WARMUP_EPOCHS):
    if epoch <= warmup_epochs:
        return 0.0
    return max_weight * min(1.0, (epoch - warmup_epochs) / 5.0)


def get_kl_weight(epoch, max_weight=KL_WEIGHT, warmup_epochs=KL_WARMUP_EPOCHS):
    if epoch <= warmup_epochs:
        return 0.0
    return max_weight * min(1.0, (epoch - warmup_epochs) / 3.0)


def get_contrast_weight(
    epoch, max_weight=CONTRAST_WEIGHT, warmup_epochs=CONTRAST_WARMUP_EPOCHS
):
    if epoch <= warmup_epochs:
        return 0.0
    return max_weight * min(1.0, (epoch - warmup_epochs) / 3.0)


def mean_pool(hidden, mask):
    m = mask.unsqueeze(-1).float()
    return F.normalize((hidden * m).sum(1) / m.sum(1).clamp(min=1), p=2, dim=-1)


@torch.no_grad()
def evaluate_mlm_loss(model, sequences, seq_tok, device, mask_prob=0.30, batch_size=16, seed=0):
    model.eval()
    mask_id = seq_tok.mask_token_id
    pad_id = seq_tok.pad_token_id
    crit = nn.CrossEntropyLoss(ignore_index=-100)

    rng = random.Random(seed)
    seqs = list(sequences)
    rng.shuffle(seqs)

    total_loss, n_batches = 0.0, 0
    torch_rng_state = torch.get_rng_state()
    torch.manual_seed(seed + 1234)

    for i in range(0, len(seqs), batch_size):
        batch = seqs[i : i + batch_size]
        encoded = [seq_tok.encode(s)[:MAX_LEN] for s in batch]
        if isinstance(encoded[0], torch.Tensor):
            encoded = [e.tolist() for e in encoded]
        max_l = max(len(e) for e in encoded)
        b_seq = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        for j, e in enumerate(encoded):
            b_seq[j, : len(e)] = torch.tensor(e)
        b_seq = b_seq.to(device)

        labels = b_seq.clone()
        non_pad = b_seq != pad_id
        m_idx = (
            torch.bernoulli(torch.full(labels.shape, mask_prob, device=device)).bool() & non_pad
        )
        b_masked = b_seq.clone()
        b_masked[m_idx] = mask_id
        labels[~m_idx] = -100

        with autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(sequence_tokens=b_masked)
            loss = crit(
                out.sequence_logits.view(-1, out.sequence_logits.size(-1)), labels.view(-1)
            )
        total_loss += loss.item()
        n_batches += 1

    torch.set_rng_state(torch_rng_state)
    model.train()
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_classification(model, cls_head, cls_val_loader, device):
    model.eval()
    cls_head.eval()
    all_probs, all_labels = [], []

    for b_seq, attention_mask, labels in cls_val_loader:
        b_seq = b_seq.to(device)
        attention_mask = attention_mask.to(device)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(sequence_tokens=b_seq)
            logits = cls_head(out.embeddings.float(), attention_mask)
        all_probs.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
        all_labels.extend(labels.numpy().tolist())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    auroc = roc_auc_score(all_labels, all_probs)
    acc = accuracy_score(all_labels, (all_probs > 0.5).astype(int))

    model.train()
    cls_head.train()
    return {"auroc": auroc, "accuracy": acc, "n_samples": len(all_labels)}


@torch.no_grad()
def evaluate_order_sensitivity(model, seq_tokenizer, sequences, device, n_shuffle=10):
    model.eval()
    pad_id = seq_tokenizer.pad_token_id

    eval_rng = random.Random(SEED + 777)
    shuffle_seqs, shuffle_to_real = [], []
    for i, seq in enumerate(sequences):
        shufs = set()
        attempts = 0
        sl = list(seq)
        while len(shufs) < n_shuffle and attempts < n_shuffle * 20:
            eval_rng.shuffle(sl)
            sh = "".join(sl)
            if sh != seq:
                shufs.add(sh)
            attempts += 1
        shuffle_seqs.extend(list(shufs))
        shuffle_to_real.extend([i] * len(shufs))

    def get_emb_batched(seqs, batch_size=32):
        embs = []
        for i in range(0, len(seqs), batch_size):
            batch = seqs[i : i + batch_size]
            encoded = [seq_tokenizer.encode(s)[:MAX_LEN] for s in batch]
            if len(encoded) > 0 and isinstance(encoded[0], torch.Tensor):
                encoded = [e.tolist() for e in encoded]
            max_l = max(len(e) for e in encoded)
            input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(batch), max_l), dtype=torch.bool, device=device)
            for j, e in enumerate(encoded):
                input_ids[j, : len(e)] = torch.tensor(e, device=device)
                attn_mask[j, : len(e)] = True
            out = model(sequence_tokens=input_ids)
            embs.append(mean_pool(out.embeddings, attn_mask).cpu().float())
        return torch.cat(embs, 0).numpy()

    real_emb = get_emb_batched(sequences)
    shuf_emb = get_emb_batched(shuffle_seqs)

    s2r = np.array(shuffle_to_real)
    oscs_list = []
    for i in range(len(sequences)):
        own_idx = np.where(s2r == i)[0]
        if len(own_idx) > 0:
            oscs_list.append(float(np.mean(real_emb[i] @ shuf_emb[own_idx].T)))

    model.train()
    return {"oscs": float(np.mean(oscs_list)) if oscs_list else 1.0, "n_seqs": len(sequences)}


def load_eval_sequences(json_path, n=300, min_len=5, max_len=100, seed=42):
    with open(json_path) as f:
        data = json.load(f)
    seqs = []
    for item in data:
        seq = item.get("sequence", "")
        if min_len <= len(seq) <= max_len and all(c in "ACDEFGHIKLMNPQRSTVWY" for c in seq):
            seqs.append(seq)
    seqs = list(set(seqs))
    return random.Random(seed).sample(seqs, min(n, len(seqs)))


@torch.no_grad()
def monitor_generation_diversity(
    model,
    seq_tok,
    tok_to_aa,
    aa_to_tok,
    device,
    n_seqs=50,
    seq_len=20,
    temperature=0.8,
    top_k=20,
    n_refine_steps=5,
):
    model.eval()
    mask_id = seq_tok.mask_token_id
    pad_id = seq_tok.pad_token_id

    test_enc = seq_tok.encode("AG")
    if isinstance(test_enc, torch.Tensor):
        test_enc = test_enc.tolist()
    bos_id, eos_id = test_enc[0], test_enc[-1]

    aa_token_ids = list(aa_to_tok.values())
    aa_id_tensor = torch.tensor(aa_token_ids, device=device, dtype=torch.long)

    all_aa_counts = Counter()
    generated_seqs = []

    for _ in range(n_seqs):
        total_len = seq_len + 2
        tokens = torch.full((1, total_len), pad_id, dtype=torch.long, device=device)
        tokens[0, 0] = bos_id
        tokens[0, 1 : seq_len + 1] = mask_id
        tokens[0, seq_len + 1] = eos_id

        remaining = set(range(1, seq_len + 1))
        positions_per_step = max(1, seq_len // n_refine_steps)

        for step in range(n_refine_steps):
            if not remaining:
                break
            logits = model(sequence_tokens=tokens).sequence_logits.float()
            pos_list = list(remaining)
            confidences, sampled_tids = [], []

            for pos in pos_list:
                aa_logits = logits[0, pos][aa_id_tensor] / temperature
                aa_probs = F.softmax(aa_logits, dim=-1)
                topk_probs, topk_idx = aa_probs.topk(min(top_k, len(aa_probs)))
                topk_probs = topk_probs / topk_probs.sum()
                chosen = topk_idx[torch.multinomial(topk_probs, 1).item()].item()
                confidences.append(aa_probs.max().item())
                sampled_tids.append(aa_token_ids[chosen])

            n_unmask = positions_per_step if step < n_refine_steps - 1 else len(pos_list)
            n_unmask = min(n_unmask, len(pos_list))
            for i in sorted(range(len(pos_list)), key=lambda i: confidences[i], reverse=True)[
                :n_unmask
            ]:
                tokens[0, pos_list[i]] = sampled_tids[i]
                remaining.discard(pos_list[i])

        seq = "".join(tok_to_aa.get(tokens[0, p].item(), "") for p in range(1, seq_len + 1))
        if seq:
            generated_seqs.append(seq)
            all_aa_counts.update(seq)

    model.train()

    if not all_aa_counts:
        return {
            "n_unique_aa": 0,
            "top3_frac": 1.0,
            "collapse_warning": True,
            "aa_dist": {},
            "sequences": [],
        }

    total = sum(all_aa_counts.values())
    top3_frac = sum(c for _, c in all_aa_counts.most_common(3)) / total
    aa_dist = {aa: all_aa_counts.get(aa, 0) / total for aa in AA_LIST}

    kl = 0
    for aa in AA_LIST:
        p = aa_dist.get(aa, 0)
        if p > 0:
            kl += p * np.log(p / AMP_AA_FREQ.get(aa, 0.01))

    return {
        "n_unique_aa": len(all_aa_counts),
        "top3_frac": top3_frac,
        "top3_aa": [aa for aa, _ in all_aa_counts.most_common(3)],
        "kl_vs_target": kl,
        "collapse_warning": len(all_aa_counts) < 10 or top3_frac > 0.70,
        "aa_dist": aa_dist,
        "sequences": generated_seqs[:5],
    }


def train():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ddp", action="store_true", help="使用DDP多卡训练")
    parser.add_argument("--smoke", action="store_true", help="冒烟测试: 只跑 30 步就退出, 确认不报错")
    args = parser.parse_args()

    if args.ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, local_rank, world_size = 0, 0, 1
        device = torch.device(DEVICE)

    random.seed(SEED + rank)
    np.random.seed(SEED + rank)
    torch.manual_seed(SEED + rank)

    log = setup_logger(SAVE_DIR, rank)

    log.info("=" * 70)
    log.info(" ESM3-Order: 类似物感知对比损失 + embedding 锚定")
    log.info(f" Starting from: vanilla {MODEL_NAME}")
    log.info(f" LoRA: r={LORA_R}, alpha={LORA_ALPHA}")
    log.info(f" Device: {device} | DDP: {args.ddp} | world_size: {world_size}")
    log.info(f" CLS weight: {CLS_WEIGHT} | KL weight: {KL_WEIGHT}")
    log.info(
        f" Contrastive: w={CONTRAST_WEIGHT}  "
        f"hinge(m={CONTRAST_MARGIN},w={CTR_W_HINGE})  "
        f"triplet(m={CONTRAST_MARGIN_TRIPLET},w={CTR_W_TRIPLET})  "
        f"real(m={CONTRAST_MARGIN_REAL},w={CTR_W_REAL})"
    )
    log.info(f" Embedding anchor weight: {ANCHOR_WEIGHT}")
    log.info("=" * 70)

    log.info("加载 vanilla ESM3 + 新建 LoRA...")
    base = ESM3.from_pretrained(MODEL_NAME, device=torch.device("cpu")).float()
    for p in base.parameters():
        p.requires_grad = False

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )
    model = get_peft_model(base, lora_config).to(device)
    if rank == 0:
        model.print_trainable_parameters()
    for name, param in model.named_parameters():
        if "lora" in name.lower():
            param.requires_grad = True

    tokenizers = model.tokenizers
    pad_id = tokenizers.sequence.pad_token_id
    mask_id = tokenizers.sequence.mask_token_id

    tok_to_aa, aa_to_tok = build_aa_token_map(tokenizers.sequence)
    aa_token_ids = sorted(aa_to_tok.values())
    log.info(f"AA token map: {len(tok_to_aa)} entries")

    hidden_dim, vocab_size = 1536, 64
    try:
        test_seq = tokenizers.sequence.encode("ACDEFG")
        test_input = (
            test_seq.unsqueeze(0)
            if isinstance(test_seq, torch.Tensor)
            else torch.tensor(test_seq, dtype=torch.long).unsqueeze(0)
        ).to(device)
        with torch.no_grad():
            test_out = model(sequence_tokens=test_input)
            hidden_dim = test_out.embeddings.shape[-1]
            vocab_size = test_out.sequence_logits.shape[-1]
        log.info(f"hidden_dim: {hidden_dim}, vocab_size: {vocab_size}")
    except Exception:
        log.info(f"Using defaults: hidden_dim={hidden_dim}, vocab_size={vocab_size}")

    log.info("加载 frozen vanilla ESM3 (KL 防坍塌 + embedding 锚定)...")
    frozen_ref = ESM3.from_pretrained(MODEL_NAME, device=torch.device("cpu")).float()
    frozen_ref = frozen_ref.to(device).eval()
    for p in frozen_ref.parameters():
        p.requires_grad = False

    cls_head = AMPClassificationHead(
        input_dim=hidden_dim, hidden_dim=CLS_HIDDEN_DIM, dropout=CLS_DROPOUT
    ).to(device)

    if rank == 0:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in model.parameters())
        log.info(
            f"ESM3 trainable: {trainable:,} / {total_p:,} " f"({100*trainable/total_p:.2f}%)"
        )

    if args.ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        model._set_static_graph()
        cls_head = DDP(cls_head, device_ids=[local_rank])
        model_unwrapped = model.module
        cls_head_unwrapped = cls_head.module
    else:
        model_unwrapped = model
        cls_head_unwrapped = cls_head

    mlm_dataset = AMPDataset(
        AMP_TRAIN_JSON, tokenizers.sequence, max_len=MAX_LEN, verbose=(rank == 0)
    )
    cls_train_dataset = ClassificationDataset(CLS_TRAIN_JSON, tokenizers.sequence, MAX_LEN)
    cls_val_dataset = ClassificationDataset(CLS_VAL_JSON, tokenizers.sequence, MAX_LEN)

    n_pos = sum(1 for d in cls_train_dataset.data if d["label"] == 1)
    n_neg = len(cls_train_dataset.data) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    log.info(f"CLS pos_weight: {pos_weight.item():.2f}")

    if args.ddp:
        mlm_sampler = DistributedSampler(
            mlm_dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED
        )
        mlm_loader = DataLoader(
            mlm_dataset,
            batch_size=BATCH_SIZE,
            sampler=mlm_sampler,
            collate_fn=collate_amp,
            num_workers=4,
            drop_last=True,
            pin_memory=True,
        )
        cls_sampler = DistributedSampler(
            cls_train_dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED
        )
        cls_train_loader = DataLoader(
            cls_train_dataset,
            batch_size=CLS_BATCH_SIZE,
            sampler=cls_sampler,
            collate_fn=collate_cls,
            num_workers=2,
            drop_last=True,
            pin_memory=True,
        )
    else:
        mlm_loader = DataLoader(
            mlm_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=collate_amp,
            num_workers=4,
            drop_last=True,
            pin_memory=True,
        )
        cls_train_loader = DataLoader(
            cls_train_dataset,
            batch_size=CLS_BATCH_SIZE,
            shuffle=True,
            collate_fn=collate_cls,
            num_workers=2,
            drop_last=True,
            pin_memory=True,
        )

    cls_val_loader = DataLoader(
        cls_val_dataset,
        batch_size=CLS_BATCH_SIZE * 2,
        shuffle=False,
        collate_fn=collate_cls,
        num_workers=2,
        pin_memory=True,
    )

    if rank == 0:
        log.info(f"MLM train: {len(mlm_dataset)} seqs, ~{len(mlm_loader)} steps/epoch")
        log.info(f"CLS train: {len(cls_train_dataset)} seqs")

    amp_val_seqs = amp_eval_seqs = microbe_eval_seqs = None
    if rank == 0:
        amp_val_seqs = load_eval_sequences(AMP_VAL_JSON, EVAL_N_VAL_SEQ, seed=SEED + 222)
        amp_eval_seqs = load_eval_sequences(AMP_VAL_JSON, EVAL_N_REAL, seed=SEED + 111)
        log.info(f"AMP val: {len(amp_val_seqs)} | OSCS eval: {len(amp_eval_seqs)}")
        if os.path.exists(MICROBE_EVAL_JSON):
            microbe_eval_seqs = load_eval_sequences(
                MICROBE_EVAL_JSON, EVAL_N_REAL, seed=SEED + 999
            )
            log.info(f"Microbe eval: {len(microbe_eval_seqs)}")

    all_trainable_params = list(filter(lambda p: p.requires_grad, model.parameters())) + list(
        cls_head.parameters()
    )
    opt = optim.AdamW(all_trainable_params, lr=LR, weight_decay=0.01)
    total_steps = len(mlm_loader) * EPOCHS // GRAD_ACC

    def lr_lambda(step):
        if step < WARMUP_STEPS:
            return step / max(1, WARMUP_STEPS)
        progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    mlm_crit = nn.CrossEntropyLoss(ignore_index=-100)
    cls_crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = GradScaler("cuda")
    os.makedirs(SAVE_DIR, exist_ok=True)

    history = []
    best_val_loss = float("inf")
    patience_counter = 0

    if rank == 0 and not args.smoke:
        log.info("\n" + "=" * 70)
        log.info("训练前基线")
        log.info("=" * 70)

        baseline_losses = {}
        for mp in EVAL_MASK_PROBS:
            l = evaluate_mlm_loss(
                model_unwrapped,
                amp_val_seqs,
                tokenizers.sequence,
                device,
                mask_prob=mp,
                seed=SEED,
            )
            baseline_losses[f"mlm@{mp}"] = l
            log.info(f"  MLM loss @ mask={mp:.2f}: {l:.4f}")

        baseline_oscs = evaluate_order_sensitivity(
            model_unwrapped,
            tokenizers.sequence,
            amp_eval_seqs,
            device,
            n_shuffle=EVAL_N_SHUFFLE,
        )["oscs"]
        log.info(f"  AMP OSCS: {baseline_oscs:.4f}")

        baseline_cls = evaluate_classification(
            model_unwrapped, cls_head_unwrapped, cls_val_loader, device
        )
        log.info(f"  CLS baseline: AUROC={baseline_cls['auroc']:.4f}")

        gen_div = monitor_generation_diversity(
            model_unwrapped,
            tokenizers.sequence,
            tok_to_aa,
            aa_to_tok,
            device,
            GEN_MONITOR_N,
            GEN_MONITOR_LEN,
        )
        log.info(
            f"  Gen diversity: unique_AA={gen_div['n_unique_aa']}/20, "
            f"top3={gen_div['top3_frac']:.2%}"
        )

        microbe_oscs = None
        if microbe_eval_seqs:
            microbe_oscs = evaluate_order_sensitivity(
                model_unwrapped,
                tokenizers.sequence,
                microbe_eval_seqs,
                device,
                n_shuffle=EVAL_N_SHUFFLE,
            )["oscs"]
            log.info(f"  Microbe OSCS: {microbe_oscs:.4f}")

        best_val_loss = baseline_losses[f"mlm@{EVAL_PRIMARY_MASK_PROB}"]
        history.append(
            {
                "epoch": 0,
                "val_loss": best_val_loss,
                "val_losses_by_mask": baseline_losses,
                "amp_oscs": baseline_oscs,
                "microbe_oscs": microbe_oscs,
                "cls_auroc": baseline_cls["auroc"],
                "gen_unique_aa": gen_div["n_unique_aa"],
            }
        )

    for epoch in range(1, EPOCHS + 1):
        if args.ddp:
            mlm_sampler.set_epoch(epoch)
            cls_sampler.set_epoch(epoch)
        model.train()
        cls_head.train()

        cur_mask_prob = get_mask_prob(epoch, EPOCHS)
        cur_cls_weight = get_cls_weight(epoch)
        cur_kl_weight = get_kl_weight(epoch)
        cur_contrast_weight = get_contrast_weight(epoch)

        epoch_mlm = epoch_cls = epoch_kl = epoch_contrast = epoch_anchor = 0.0
        ep_cos_a = ep_cos_s = ep_cos_o = 0.0
        n_mlm_steps, n_cls_steps, n_ctr_steps = 0, 0, 0
        opt.zero_grad()

        cls_iter = iter(cls_train_loader)
        pbar = tqdm(
            mlm_loader,
            desc=f"Ep {epoch}/{EPOCHS} (mask={cur_mask_prob:.2f}, "
            f"ctr={cur_contrast_weight:.2f}, anc={ANCHOR_WEIGHT:.2f})",
            disable=(rank != 0),
        )

        for step, (b_seq, lengths, analog_token_lists) in enumerate(pbar):
            if args.smoke and step >= 30:
                log.info("\n[smoke] 30 步无报错, 退出")
                return

            for i in range(b_seq.size(0)):
                b_seq[i, lengths[i].item() :] = pad_id

            b_seq = b_seq.to(device)
            lengths = lengths.to(device)

            labels = b_seq.clone()
            non_pad = b_seq != pad_id
            m_idx = (
                torch.bernoulli(torch.full(labels.shape, cur_mask_prob, device=device)).bool()
                & non_pad
            )
            b_masked = b_seq.clone()
            b_masked[m_idx] = mask_id
            labels[~m_idx] = -100

            with autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(sequence_tokens=b_masked)
                seq_logits = out.sequence_logits.float()
                mlm_loss = mlm_crit(seq_logits.view(-1, seq_logits.size(-1)), labels.view(-1))
                total_loss = mlm_loss

                kl_loss_val = 0.0
                if cur_kl_weight > 0:
                    with torch.no_grad():
                        frozen_logits = frozen_ref(
                            sequence_tokens=b_masked
                        ).sequence_logits.float()
                    kl_loss = compute_kl_from_base(
                        seq_logits, frozen_logits, m_idx, aa_token_ids
                    )
                    total_loss = total_loss + cur_kl_weight * kl_loss
                    kl_loss_val = kl_loss.item()
                    epoch_kl += kl_loss_val

            contrast_loss_val = 0.0
            ctr_parts = {}
            if cur_contrast_weight > 0:
                with autocast(device_type="cuda", dtype=torch.bfloat16):
                    contrast_loss, ctr_parts = compute_contrastive(
                        model,
                        b_seq,
                        lengths,
                        analog_token_lists,
                        pad_id,
                        device,
                        margin_shuffle=CONTRAST_MARGIN,
                        margin_triplet=CONTRAST_MARGIN_TRIPLET,
                        margin_real=CONTRAST_MARGIN_REAL,
                        w_hinge=CTR_W_HINGE,
                        w_triplet=CTR_W_TRIPLET,
                        w_real=CTR_W_REAL,
                        n_shuffle=CONTRAST_N_SHUFFLE,
                    )
                total_loss = total_loss + cur_contrast_weight * contrast_loss
                contrast_loss_val = contrast_loss.item()
                epoch_contrast += contrast_loss_val
                if ctr_parts:
                    ep_cos_a += ctr_parts.get("cos_analog", 0.0)
                    ep_cos_s += ctr_parts.get("cos_shuffle", 0.0)
                    ep_cos_o += ctr_parts.get("cos_other", 0.0)
                    n_ctr_steps += 1

            anchor_loss_val = 0.0
            if ANCHOR_WEIGHT > 0:
                with autocast(device_type="cuda", dtype=torch.bfloat16):
                    anchor_loss = compute_embedding_anchor(
                        model, frozen_ref, b_seq, lengths, device
                    )
                total_loss = total_loss + ANCHOR_WEIGHT * anchor_loss
                anchor_loss_val = anchor_loss.item()
                epoch_anchor += anchor_loss_val

            cls_loss_val = 0.0
            if cur_cls_weight > 0:
                try:
                    cls_batch = next(cls_iter)
                except StopIteration:
                    cls_iter = iter(cls_train_loader)
                    cls_batch = next(cls_iter)

                cls_tokens, cls_mask, cls_labels = cls_batch
                cls_tokens = cls_tokens.to(device)
                cls_mask = cls_mask.to(device)
                cls_labels = cls_labels.to(device)

                with autocast(device_type="cuda", dtype=torch.bfloat16):
                    cls_out = model(sequence_tokens=cls_tokens)
                    cls_logits = cls_head(cls_out.embeddings.float(), cls_mask)
                    cls_loss = cls_crit(cls_logits, cls_labels)

                total_loss = total_loss + cur_cls_weight * cls_loss
                cls_loss_val = cls_loss.item()
                epoch_cls += cls_loss_val
                n_cls_steps += 1

            scaler.scale(total_loss / GRAD_ACC).backward()

            if (step + 1) % GRAD_ACC == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(all_trainable_params, max_norm=1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                scheduler.step()

            epoch_mlm += mlm_loss.item()
            n_mlm_steps += 1

            if rank == 0 and step % 20 == 0:
                pbar.set_postfix(
                    {
                        "mlm": f"{mlm_loss.item():.3f}",
                        "ctr": f"{contrast_loss_val:.3f}",
                        "anc": f"{anchor_loss_val:.3f}",
                        "a/o/s": f"{ctr_parts.get('cos_analog', 0):.2f}/"
                        f"{ctr_parts.get('cos_other', 0):.2f}/"
                        f"{ctr_parts.get('cos_shuffle', 0):.2f}",
                        "lr": f"{scheduler.get_last_lr()[0]:.1e}",
                    }
                )

        avg_mlm = epoch_mlm / max(n_mlm_steps, 1)
        avg_cls = epoch_cls / max(n_cls_steps, 1) if n_cls_steps else 0.0
        avg_kl = epoch_kl / max(n_mlm_steps, 1)
        avg_ctr = epoch_contrast / max(n_mlm_steps, 1)
        avg_anc = epoch_anchor / max(n_mlm_steps, 1)
        avg_cos_a = ep_cos_a / max(n_ctr_steps, 1)
        avg_cos_s = ep_cos_s / max(n_ctr_steps, 1)
        avg_cos_o = ep_cos_o / max(n_ctr_steps, 1)

        if args.ddp:
            t = torch.tensor(
                [avg_mlm, avg_cls, avg_kl, avg_ctr, avg_anc, avg_cos_a, avg_cos_s, avg_cos_o],
                device=device,
            )
            dist.all_reduce(t, op=dist.ReduceOp.AVG)
            (avg_mlm, avg_cls, avg_kl, avg_ctr, avg_anc, avg_cos_a, avg_cos_s, avg_cos_o) = [
                x.item() for x in t
            ]

        should_stop = False
        if rank == 0:
            log.info(
                f"\nEpoch {epoch} | mlm={avg_mlm:.4f} | cls={avg_cls:.4f} | "
                f"kl={avg_kl:.4f} | ctr={avg_ctr:.4f} | anc={avg_anc:.4f}"
            )
            log.info(
                f"  cos: analog={avg_cos_a:.4f}  other={avg_cos_o:.4f}  "
                f"shuffle={avg_cos_s:.4f}   "
                f"(要 analog > other > shuffle, 裕度 "
                f"a-o={avg_cos_a-avg_cos_o:+.4f} a-s={avg_cos_a-avg_cos_s:+.4f})"
            )

            if epoch % EVAL_EVERY == 0:
                val_losses = {}
                for mp in EVAL_MASK_PROBS:
                    val_losses[f"mlm@{mp}"] = evaluate_mlm_loss(
                        model_unwrapped,
                        amp_val_seqs,
                        tokenizers.sequence,
                        device,
                        mask_prob=mp,
                        seed=SEED,
                    )
                primary_loss = val_losses[f"mlm@{EVAL_PRIMARY_MASK_PROB}"]
                log.info(
                    "  Valid MLM: "
                    + "  ".join(
                        f"@{mp:.2f}={val_losses[f'mlm@{mp}']:.3f}" for mp in EVAL_MASK_PROBS
                    )
                )
                log.info(f"  Primary: {primary_loss:.4f} (best={best_val_loss:.4f})")

                cls_metrics = evaluate_classification(
                    model_unwrapped, cls_head_unwrapped, cls_val_loader, device
                )
                log.info(
                    f"  CLS: AUROC={cls_metrics['auroc']:.4f}, "
                    f"Acc={cls_metrics['accuracy']:.4f}"
                )

                amp_oscs = evaluate_order_sensitivity(
                    model_unwrapped,
                    tokenizers.sequence,
                    amp_eval_seqs,
                    device,
                    n_shuffle=EVAL_N_SHUFFLE,
                )["oscs"]
                microbe_oscs = None
                if microbe_eval_seqs:
                    microbe_oscs = evaluate_order_sensitivity(
                        model_unwrapped,
                        tokenizers.sequence,
                        microbe_eval_seqs,
                        device,
                        n_shuffle=EVAL_N_SHUFFLE,
                    )["oscs"]
                log.info(
                    f"  OSCS: AMP={amp_oscs:.4f}  "
                    f"Microbe={microbe_oscs if microbe_oscs else 'NA'}"
                )

                gen_div = monitor_generation_diversity(
                    model_unwrapped,
                    tokenizers.sequence,
                    tok_to_aa,
                    aa_to_tok,
                    device,
                    GEN_MONITOR_N,
                    GEN_MONITOR_LEN,
                )
                log.info(
                    f"  Gen diversity: unique_AA={gen_div['n_unique_aa']}/20, "
                    f"top3={gen_div['top3_frac']:.2%}"
                )
                if gen_div["collapse_warning"]:
                    log.info(f"  *** MODE COLLAPSE WARNING at epoch {epoch}! ***")
                for s in gen_div.get("sequences", [])[:3]:
                    log.info(f"    sample: {s}")

                if primary_loss < best_val_loss - MIN_DELTA:
                    best_val_loss = primary_loss
                    patience_counter = 0
                    log.info("  >>> New best valid MLM loss!")
                    best_path = os.path.join(SAVE_DIR, "best_model")
                    model_unwrapped.save_pretrained(best_path)
                    torch.save(
                        {
                            "state_dict": cls_head_unwrapped.state_dict(),
                            "config": {
                                "input_dim": hidden_dim,
                                "hidden_dim": CLS_HIDDEN_DIM,
                                "dropout": CLS_DROPOUT,
                            },
                            "cls_auroc": cls_metrics["auroc"],
                        },
                        os.path.join(best_path, "cls_head.pt"),
                    )
                    log.info(f"  Saved: {best_path}")
                else:
                    patience_counter += 1
                    log.info(f"  patience: {patience_counter}/{PATIENCE}")

                should_stop = patience_counter >= PATIENCE

                history.append(
                    {
                        "epoch": epoch,
                        "train_mlm": avg_mlm,
                        "train_cls": avg_cls,
                        "train_kl": avg_kl,
                        "train_contrast": avg_ctr,
                        "train_anchor": avg_anc,
                        "cos_analog": avg_cos_a,
                        "cos_other": avg_cos_o,
                        "cos_shuffle": avg_cos_s,
                        "lr": scheduler.get_last_lr()[0],
                        "mask_prob": cur_mask_prob,
                        "val_loss": primary_loss,
                        "val_losses_by_mask": val_losses,
                        "cls_auroc": cls_metrics["auroc"],
                        "cls_accuracy": cls_metrics["accuracy"],
                        "amp_oscs": amp_oscs,
                        "microbe_oscs": microbe_oscs,
                        "gen_unique_aa": gen_div["n_unique_aa"],
                        "gen_top3_frac": gen_div["top3_frac"],
                        "gen_collapse": gen_div["collapse_warning"],
                        "best_val_loss": best_val_loss,
                    }
                )

            save_path = os.path.join(SAVE_DIR, f"epoch_{epoch}")
            model_unwrapped.save_pretrained(save_path)
            torch.save(
                {
                    "state_dict": cls_head_unwrapped.state_dict(),
                    "config": {
                        "input_dim": hidden_dim,
                        "hidden_dim": CLS_HIDDEN_DIM,
                        "dropout": CLS_DROPOUT,
                    },
                },
                os.path.join(save_path, "cls_head.pt"),
            )

            with open(os.path.join(SAVE_DIR, "history.json"), "w") as f:
                json.dump(history, f, indent=2)

        if args.ddp:
            stop_t = torch.tensor([1 if should_stop else 0], device=device)
            dist.broadcast(stop_t, src=0)
            if stop_t.item() == 1:
                break
            dist.barrier()
        elif should_stop:
            break

    if rank == 0:
        log.info(f"\n{'='*70}")
        log.info(" done!")
        log.info(f" Best valid MLM loss: {best_val_loss:.4f}")
        log.info(f" Best model: {os.path.join(SAVE_DIR, 'best_model')}")
        log.info(f"{'='*70}")

    if args.ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    train()
