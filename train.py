"""Spoken grammar scoring (1-5) from audio + transcript. Single-file training script.

Frozen wav2vec2-base + frozen bert-base-uncased -> learnable softmax layer mixes ->
audio: Linear->TransformerEncoderLayer->masked attention pooling (a)
text : Linear->BiGRU (packed)->[masked mean ; masked max]->Linear (t)
cross: text queries attend audio frames, residual+LayerNorm, masked mean (c)
fusion: per-source, per-dim softmax gate over (a, t, c) -> MLP -> 1 + 4*sigmoid.

Run:  python train.py                      (GPU if present)
      python train.py --device cpu --limit 8 --max_audio_sec 10 --epochs 1
      python train.py --selfcheck
"""
import argparse, math, os, random, time
from functools import partial

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))

import av
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import BertModel, BertTokenizerFast, Wav2Vec2Model

SR = 16000
W2V, BERT = "facebook/wav2vec2-base", "bert-base-uncased"


# ----------------------------------------------------------------------------- data
def load_audio(path, sr=SR):
    """Verified loader: any container/codec/rate/channels -> mono float32 tensor at sr."""
    rs = av.AudioResampler(format="flt", layout="mono", rate=sr)
    out = []
    with av.open(path) as c:
        for fr in c.decode(c.streams.audio[0]):
            for o in rs.resample(fr):
                out.append(o.to_ndarray().reshape(-1))
        for o in rs.resample(None):
            out.append(o.to_ndarray().reshape(-1))
    return torch.from_numpy(np.concatenate(out))


def score_bin(y):
    return 0 if y <= 2 else 1 if y == 2.5 else 2 if y == 3 else 3


def make_split(root, seed, val_frac=0.2, out="split.csv"):
    """Stratified 80/20 split of train.csv on bins (<=2, 2.5, 3, >=3.5); saved to split.csv."""
    df = pd.read_csv(os.path.join(root, "csvs", "train.csv"))
    df["bin"] = df["label"].map(score_bin)
    df["split"] = "train"
    g = torch.Generator().manual_seed(seed)
    for b, idx in df.groupby("bin").groups.items():
        idx = list(idx)
        n_val = int(round(val_frac * len(idx)))
        perm = torch.randperm(len(idx), generator=g).tolist()
        df.loc[[idx[i] for i in perm[:n_val]], "split"] = "val"
    df.to_csv(out, index=False)
    return df


class GrammarDataset(Dataset):
    """Reads each clip from disk on request: truncate -> (train) gain -> (train) noise -> normalise."""

    def __init__(self, items, audio_dir, max_audio_sec, train, aug=True):
        self.items = items  # list of dicts: filename, label, text
        self.audio_dir, self.max_len = audio_dir, int(max_audio_sec * SR)
        self.train, self.aug = train, aug

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        x = load_audio(os.path.join(self.audio_dir, it["filename"] + ".wav"))[: self.max_len]
        gain_db = snr_db = float("nan")
        if self.train and self.aug:  # torch RNG only (seeded per worker by the DataLoader)
            gain_db = torch.empty(1).uniform_(-6.0, 6.0).item()
            x = x * 10.0 ** (gain_db / 20.0)
            snr_db = torch.empty(1).uniform_(15.0, 30.0).item()
            p_sig = x.pow(2).mean()  # post-gain signal power
            x = x + torch.randn_like(x) * torch.sqrt(p_sig / 10.0 ** (snr_db / 10.0))
        x = (x - x.mean()) / torch.sqrt(x.var() + 1e-7)  # same as Wav2Vec2FeatureExtractor do_normalize
        wi = torch.utils.data.get_worker_info()
        return {"audio": x, "label": float(it["label"]), "text": it["text"], "id": it["filename"],
                "gain_db": gain_db, "snr_db": snr_db, "worker": wi.id if wi else -1}


class Collator:
    """Pads audio (zeros) + keeps true lengths; tokenises text. A class, not a lambda (Windows spawn)."""

    def __init__(self, tokenizer, max_tokens=256):
        self.tok, self.max_tokens = tokenizer, max_tokens

    def __call__(self, batch):
        lens = torch.tensor([b["audio"].numel() for b in batch], dtype=torch.long)
        audio = torch.zeros(len(batch), int(lens.max()))
        for i, b in enumerate(batch):
            audio[i, : lens[i]] = b["audio"]
        enc = self.tok([b["text"] for b in batch], padding=True, truncation=True,
                       max_length=self.max_tokens, return_tensors="pt")
        return {"audio": audio, "audio_lens": lens, "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "label": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
                "id": [b["id"] for b in batch],
                "gain_db": torch.tensor([b["gain_db"] for b in batch]),
                "snr_db": torch.tensor([b["snr_db"] for b in batch]),
                "worker": torch.tensor([b["worker"] for b in batch])}


def seed_worker(worker_id):
    # torch already seeds each worker with base_seed + worker_id (base_seed drawn from the
    # loader's seeded generator) -> distinct per worker, reproducible per seed. Mirror it to
    # numpy/random in case any library uses them.
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, batch_size, shuffle, num_workers, seed, collate):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=collate, worker_init_fn=seed_worker, generator=g,
                      persistent_workers=num_workers > 0)


def build_datasets(args):
    root = args.data_root
    split = make_split(root, args.seed)
    tr = pd.read_csv(args.transcripts, keep_default_na=False)
    tr = tr[tr["split"] == "train"].set_index("filename")["text"]  # key = split + filename
    missing = set(split["filename"]) - set(tr.index)
    assert not missing, f"no transcript for {missing}"
    items = {s: [{"filename": r.filename, "label": float(r.label), "text": tr[r.filename]}
                 for r in split[split["split"] == s].itertuples()] for s in ["train", "val"]}
    if args.limit:
        items = {k: v[: args.limit] for k, v in items.items()}
    adir = os.path.join(root, "audios", "train")
    train_ds = GrammarDataset(items["train"], adir, args.max_audio_sec, train=True, aug=not args.no_aug)
    val_ds = GrammarDataset(items["val"], adir, args.max_audio_sec, train=False)
    return train_ds, val_ds


# ----------------------------------------------------------------------------- model
def masked_mean(x, pad):  # x (B,T,d), pad (B,T) True = padding
    keep = (~pad).unsqueeze(-1).to(x.dtype)
    return (x * keep).sum(1) / keep.sum(1).clamp(min=1)


class GrammarScorer(nn.Module):
    def __init__(self, d=128, dropout=0.2, label_mean=3.0):
        super().__init__()
        self.w2v = Wav2Vec2Model.from_pretrained(W2V)
        self.bert = BertModel.from_pretrained(BERT)
        for p in list(self.w2v.parameters()) + list(self.bert.parameters()):
            p.requires_grad_(False)
        na = self.w2v.config.num_hidden_layers + 1  # 13 incl. embedding/CNN output
        nt = self.bert.config.num_hidden_layers + 1  # 13 incl. embeddings
        self.lw_a = nn.Parameter(torch.zeros(na))   # one scalar per layer, init 0 -> uniform mix
        self.lw_t = nn.Parameter(torch.zeros(nt))
        ha, ht = self.w2v.config.hidden_size, self.bert.config.hidden_size

        # audio stream
        self.proj_a = nn.Linear(ha, d)
        self.enc_a = nn.TransformerEncoderLayer(d, 4, dim_feedforward=4 * d, dropout=dropout, batch_first=True)
        self.pool_a = nn.Linear(d, 1)  # attention-pooling scorer
        # text stream
        self.proj_t = nn.Linear(ht, d)
        self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.pool_t = nn.Linear(2 * d, d)  # [mean ; max] -> d
        # cross-modal
        self.xattn = nn.MultiheadAttention(d, 4, dropout=dropout, batch_first=True)
        self.xnorm = nn.LayerNorm(d)
        # fusion + head
        self.gate = nn.Linear(3 * d, 3 * d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.drop = nn.Dropout(dropout)
        # first prediction == label_mean: zero final weight, bias = logit((mean-1)/4)
        nn.init.zeros_(self.head[-1].weight)
        p = min(max((label_mean - 1.0) / 4.0, 1e-4), 1 - 1e-4)
        nn.init.constant_(self.head[-1].bias, math.log(p / (1 - p)))
        self.d, self.last_gate = d, None

    def train(self, mode=True):  # frozen encoders always stay in eval (no dropout/SpecAugment/layerdrop)
        super().train(mode)
        self.w2v.eval()
        self.bert.eval()
        return self

    # -- frozen encoders + learnable layer mixes
    def encode_audio(self, audio, audio_lens):
        with torch.no_grad():
            hs = self.w2v(audio, output_hidden_states=True).hidden_states  # 13 x (B,Ta,768)
        w = torch.softmax(self.lw_a, 0)
        h = sum(w[i] * hs[i] for i in range(len(hs)))
        frames = self.w2v._get_feat_extract_output_lengths(audio_lens).long()
        pad = torch.arange(h.size(1), device=h.device)[None, :] >= frames.to(h.device)[:, None]
        return h, pad

    def encode_text(self, input_ids, attention_mask):
        with torch.no_grad():
            hs = self.bert(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True).hidden_states
        w = torch.softmax(self.lw_t, 0)
        return sum(w[i] * hs[i] for i in range(len(hs))), attention_mask == 0

    # -- trainable part, from encoder features (also used by the padding-invariance check)
    def from_features(self, ha, apad, ht, tpad):
        # audio
        a_seq = self.enc_a(self.drop(self.proj_a(ha)), src_key_padding_mask=apad)
        s = self.pool_a(a_seq).squeeze(-1).masked_fill(apad, float("-inf"))
        a = (torch.softmax(s, 1).unsqueeze(-1) * a_seq).sum(1)
        # text (packed -> pads influence neither GRU direction)
        x = self.drop(self.proj_t(ht))
        lens = (~tpad).sum(1)
        packed = pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        t_seq, _ = pad_packed_sequence(self.gru(packed)[0], batch_first=True, total_length=x.size(1))
        t_max = t_seq.masked_fill(tpad.unsqueeze(-1), float("-inf")).max(1).values
        t = self.pool_t(torch.cat([masked_mean(t_seq, tpad), t_max], -1))
        # cross: text queries, audio keys/values
        xo, _ = self.xattn(t_seq, a_seq, a_seq, key_padding_mask=apad, need_weights=False)
        c = masked_mean(self.xnorm(t_seq + self.drop(xo)), tpad)
        # three-way gated fusion: softmax over sources, per dimension
        g = torch.softmax(self.gate(torch.cat([a, t, c], -1)).view(-1, 3, self.d), dim=1)
        self.last_gate = g
        fused = (g * torch.stack([a, t, c], 1)).sum(1)
        return 1.0 + 4.0 * torch.sigmoid(self.head(fused).squeeze(-1))  # bounded to (1, 5)

    def forward(self, audio, audio_lens, input_ids, attention_mask):
        ha, apad = self.encode_audio(audio, audio_lens)
        ht, tpad = self.encode_text(input_ids, attention_mask)
        return self.from_features(ha, apad, ht, tpad)


# ----------------------------------------------------------------------------- optim
SEQ_PREFIXES = ("proj_a", "enc_a", "pool_a", "proj_t", "gru", "pool_t", "xattn", "xnorm")
HEAD_PREFIXES = ("lw_a", "lw_t", "gate", "head")


def param_groups(model, lr_seq, lr_head, wd=0.01):
    ln_names = {f"{mn}.{pn}" for mn, m in model.named_modules() if isinstance(m, nn.LayerNorm)
                for pn, _ in m.named_parameters(recurse=False)}
    groups = {k: [] for k in ["seq_decay", "seq_no_decay", "head_decay", "head_no_decay"]}
    names = {k: [] for k in groups}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        top = n.split(".")[0]
        kind = "seq" if top in SEQ_PREFIXES else "head" if top in HEAD_PREFIXES else None
        assert kind, f"unassigned trainable param {n}"
        no_decay = "bias" in n.split(".")[-1] or n in ln_names or top in ("lw_a", "lw_t")
        k = f"{kind}_{'no_decay' if no_decay else 'decay'}"
        groups[k].append(p)
        names[k].append(n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    ids = [id(p) for g in groups.values() for p in g]
    assert len(ids) == len(set(ids)) == len(trainable), "every trainable param must be in exactly one group"
    out = []
    for k, ps in groups.items():
        out.append({"params": ps, "lr": lr_seq if k.startswith("seq") else lr_head,
                    "weight_decay": wd if k.endswith("_decay") and "no_decay" not in k else 0.0, "name": k})
    return out, names


def warmup_cosine(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


# ----------------------------------------------------------------------------- eval
def to_dev(b, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, ys, ids = [], [], []
    for b in loader:
        b = to_dev(b, device)
        preds.append(model(b["audio"], b["audio_lens"], b["input_ids"], b["attention_mask"]).float().cpu())
        ys.append(b["label"].cpu())
        ids += b["id"]
    p, y = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    pear = float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-8 and y.std() > 1e-8 else float("nan")
    return pear, rmse, p, y, ids


# ----------------------------------------------------------------------------- selfcheck
def selfcheck(model, train_ds, val_ds, collate, args, device, label_mean):
    ok = lambda c, m: print(f"  [{'PASS' if c else 'FAIL'}] {m}") or c  # noqa: E731 (not in DataLoader)
    allok = True
    print("\n=== SELFCHECK ===")
    model.train()
    allok &= ok(not model.w2v.training and not model.bert.training, "encoders in eval() after model.train()")
    allok &= ok(not any(p.requires_grad for p in model.w2v.parameters())
                and not any(p.requires_grad for p in model.bert.parameters()), "encoder params requires_grad=False")

    # one real batch of 2 clips with different lengths
    lens = [len(load_audio(os.path.join(val_ds.audio_dir, it["filename"] + ".wav"))) for it in val_ds.items]
    i_long, i_short = int(np.argmax(lens)), int(np.argmin(lens))
    b = to_dev(collate([val_ds[i_long], val_ds[i_short]]), device)
    pred = model(b["audio"], b["audio_lens"], b["input_ids"], b["attention_mask"])
    allok &= ok(bool(((pred >= 1) & (pred <= 5)).all()), f"outputs in [1,5]: {pred.tolist()}")
    allok &= ok(torch.allclose(pred, torch.full_like(pred, label_mean), atol=1e-4),
                f"initial prediction == train-label mean {label_mean:.4f}")
    g = model.last_gate
    allok &= ok(torch.allclose(g.sum(1), torch.ones_like(g.sum(1)), atol=1e-5), f"gate weights sum to 1 over 3 sources {tuple(g.shape)}")
    for n in ["lw_a", "lw_t"]:
        w = torch.softmax(getattr(model, n), 0)
        allok &= ok(abs(w.sum().item() - 1) < 1e-6 and len(w) == 13, f"{n}: softmax over {len(w)} layers sums to 1")
    F.mse_loss(pred, b["label"]).backward()
    allok &= ok(all(p.grad is None for p in list(model.w2v.parameters()) + list(model.bert.parameters())), "no grads reach frozen encoders")
    allok &= ok(all(p.grad is not None for p in model.parameters() if p.requires_grad), "every trainable param receives a grad")
    model.zero_grad(set_to_none=True)

    # masks: frame count + padding invariance of the trainable stack
    model.eval()
    with torch.no_grad():
        ha, apad = model.encode_audio(b["audio"], b["audio_lens"])
        ht, tpad = model.encode_text(b["input_ids"], b["attention_mask"])
        allok &= ok(int((~apad[0]).sum()) == ha.size(1) and bool(apad[1].any()),
                    f"audio frame mask: longest has {ha.size(1)} real frames, shorter has {int((~apad[1]).sum())} real + {int(apad[1].sum())} pad")
        j = 1  # shorter clip: trim to real length vs pad with large garbage
        La, Lt = int((~apad[j]).sum()), int((~tpad[j]).sum())
        trim = model.from_features(ha[j:j+1, :La], apad[j:j+1, :La], ht[j:j+1, :Lt], tpad[j:j+1, :Lt])
        ga = torch.cat([ha[j:j+1, :La], 100 * torch.randn(1, 37, ha.size(2), device=device)], 1)
        gt = torch.cat([ht[j:j+1, :Lt], 100 * torch.randn(1, 11, ht.size(2), device=device)], 1)
        pa = torch.cat([apad[j:j+1, :La], torch.ones(1, 37, dtype=torch.bool, device=device)], 1)
        pt = torch.cat([tpad[j:j+1, :Lt], torch.ones(1, 11, dtype=torch.bool, device=device)], 1)
        # non-trivial head so the comparison is meaningful (final weight is zero at init)
        saved = model.head[-1].weight.clone()
        model.head[-1].weight.normal_(0, 1.0)
        trim, padded = (model.from_features(ha[j:j+1, :La], apad[j:j+1, :La], ht[j:j+1, :Lt], tpad[j:j+1, :Lt]),
                        model.from_features(ga, pa, gt, pt))
        model.head[-1].weight.copy_(saved)
        allok &= ok(torch.allclose(trim, padded, atol=1e-4),
                    f"garbage in padded frames/tokens does not change output ({trim.item():.5f} vs {padded.item():.5f})")

    # augmentation: val deterministic, train random
    v1, v2 = val_ds[0], val_ds[0]
    allok &= ok(torch.equal(v1["audio"], v2["audio"]) and math.isnan(v1["gain_db"]), "val sample identical twice, no aug")
    t1, t2 = train_ds[0], train_ds[0]
    allok &= ok(not torch.equal(t1["audio"], t2["audio"]),
                f"train sample differs twice (gain {t1['gain_db']:.2f}/{t2['gain_db']:.2f} dB, SNR {t1['snr_db']:.2f}/{t2['snr_db']:.2f} dB)")

    # workers: distinct draws, reproducible with the same seed
    def first_batches(seed, n=4):
        ld = make_loader(train_ds, args.batch_size, True, 2, seed, collate)
        out = []
        for k, bb in enumerate(ld):
            out.append(bb)
            if k + 1 >= n:
                break
        return out
    r1, r2, r3 = first_batches(args.seed), first_batches(args.seed), first_batches(args.seed + 1)
    draws = {}
    for bb in r1:
        for w_, gd, sd in zip(bb["worker"].tolist(), bb["gain_db"].tolist(), bb["snr_db"].tolist()):
            draws.setdefault(w_, []).append((round(gd, 4), round(sd, 4)))
    for w_, d_ in sorted(draws.items()):
        print(f"    worker {w_}: (gain dB, SNR dB) = {d_}")
    allv = [x for d_ in draws.values() for x in d_]
    allok &= ok(len(draws) == 2 and len(set(allv)) == len(allv), "2 workers: no repeated (gain, SNR) draws")
    same = all(torch.equal(a["audio"], b_["audio"]) and a["id"] == b_["id"] for a, b_ in zip(r1, r2))
    allok &= ok(same, "same seed reproduces the first batches exactly (order + augmented audio)")
    allok &= ok(not torch.equal(r1[0]["gain_db"], r3[0]["gain_db"]), "different seed gives different draws")
    print("SELFCHECK:", "ALL PASSED" if allok else "FAILURES ABOVE")
    return allok


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.path.join("dataset 1", "dataset"))
    ap.add_argument("--transcripts", default="transcripts.csv")
    ap.add_argument("--max_audio_sec", type=float, default=60.0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr_seq", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_frac", type=float, default=0.1)
    ap.add_argument("--w_l1", type=float, default=0.3)
    ap.add_argument("--w_mse", type=float, default=0.7)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N train and N val clips")
    ap.add_argument("--no_aug", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    print(f"device={device}  args={vars(args)}")

    train_ds, val_ds = build_datasets(args)
    label_mean = float(np.mean([it["label"] for it in train_ds.items]))
    print(f"train={len(train_ds)} val={len(val_ds)} (split saved to split.csv)  train label mean={label_mean:.4f}")
    collate = Collator(BertTokenizerFast.from_pretrained(BERT), args.max_tokens)

    model = GrammarScorer(args.d, args.dropout, label_mean).to(device)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params: frozen={n_frozen:,}  trainable={n_train:,}")

    if args.selfcheck:
        raise SystemExit(0 if selfcheck(model, train_ds, val_ds, collate, args, device, label_mean) else 1)

    groups, names = param_groups(model, args.lr_seq, args.lr_head, args.weight_decay)
    opt = torch.optim.AdamW(groups, lr=args.lr_seq, weight_decay=args.weight_decay)
    print("optimizer param groups:")
    for g in opt.param_groups:
        print(f"  {g['name']:14s} lr={g['lr']:.0e} wd={g['weight_decay']:.2f} tensors={len(g['params']):3d} "
              f"params={sum(p.numel() for p in g['params']):,}")

    train_ld = make_loader(train_ds, args.batch_size, True, args.num_workers, args.seed, collate)
    val_ld = make_loader(val_ds, args.batch_size, False, args.num_workers, args.seed, collate)
    total = args.epochs * len(train_ld)
    warmup = max(1, int(args.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, partial(warmup_cosine, warmup=warmup, total=total))
    print(f"schedule: {total} optimizer steps, {warmup} warmup, cosine after")

    yv = np.array([it["label"] for it in val_ds.items])
    base_rmse = float(np.sqrt(np.mean((yv - label_mean) ** 2)))
    trainable = [p for p in model.parameters() if p.requires_grad]
    best = float("inf")
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, n, s_l1, s_mse, s_tot, gns = time.time(), 0, 0.0, 0.0, 0.0, []
        for b in train_ld:
            b = to_dev(b, device)
            pred = model(b["audio"], b["audio_lens"], b["input_ids"], b["attention_mask"])
            l1, mse = F.l1_loss(pred, b["label"]), F.mse_loss(pred, b["label"])
            loss = args.w_l1 * l1 + args.w_mse * mse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gns.append(float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)))
            opt.step()
            sched.step()
            k = len(b["id"]); n += k
            s_l1 += l1.item() * k; s_mse += mse.item() * k; s_tot += loss.item() * k
        pear, rmse, *_ = evaluate(model, val_ld, device)
        print(f"epoch {ep:2d}/{args.epochs} | train L1={s_l1/n:.4f} MSE={s_mse/n:.4f} total={s_tot/n:.4f} | "
              f"grad_norm mean={np.mean(gns):.4f} max={np.max(gns):.4f} | val Pearson={pear:.4f} RMSE={rmse:.4f} "
              f"(mean-baseline RMSE={base_rmse:.4f}) | lr_seq={opt.param_groups[0]['lr']:.2e} | {time.time()-t0:.0f}s")
        if rmse < best:
            best = rmse
            state = {k: v for k, v in model.state_dict().items() if not k.startswith(("w2v.", "bert."))}
            torch.save({"model": state, "args": vars(args), "label_mean": label_mean, "epoch": ep,
                        "val_rmse": rmse, "val_pearson": pear}, args.ckpt)
            print(f"  saved {args.ckpt} (best val RMSE {rmse:.4f})")


if __name__ == "__main__":
    main()
