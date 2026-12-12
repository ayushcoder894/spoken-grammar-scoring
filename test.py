"""Inference for the spoken grammar scorer.

Rebuilds the model (frozen wav2vec2-base + bert-base-uncased, downloaded from the HF hub),
loads the trainable weights from the checkpoint (map_location -> works on CPU),
runs without augmentation, shuffle=False, and writes preds.csv in original file order.

  python test.py                         # validation split from split.csv -> Pearson + RMSE
  python test.py --csv test.csv          # unlabelled test set -> predictions only
  python test.py --device cpu            # force CPU

Model/data classes are imported from train.py so inference uses exactly the same
architecture, loader and preprocessing as training.
"""
import argparse, os

import numpy as np
import pandas as pd
import torch

from train import BERT, Collator, GrammarDataset, GrammarScorer, make_loader, to_dev
from transformers import BertTokenizerFast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--csv", default=None, help="e.g. test.csv (looked up in <data_root>/csvs if not a path)")
    ap.add_argument("--split_csv", default="split.csv")
    ap.add_argument("--out", default="preds.csv")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = ck["args"]
    print(f"device={device} ckpt={args.ckpt} (epoch {ck['epoch']}, train-time val RMSE={ck['val_rmse']:.4f} "
          f"Pearson={ck['val_pearson']:.4f}) max_audio_sec={targs['max_audio_sec']}")
    root = targs["data_root"]

    # ---- which rows, in original file order
    if args.csv is None:
        sp = pd.read_csv(args.split_csv)
        df = sp[sp["split"] == "val"][["filename", "label"]].reset_index(drop=True)  # split.csv keeps train.csv order
        split_name, desc = "train", "validation split (split.csv)"
    else:
        path = args.csv if os.path.exists(args.csv) else os.path.join(root, "csvs", os.path.basename(args.csv))
        df = pd.read_csv(path)
        split_name, desc = os.path.splitext(os.path.basename(path))[0], path
    has_labels = "label" in df.columns
    tr = pd.read_csv(targs["transcripts"], keep_default_na=False)
    tr = tr[tr["split"] == split_name].set_index("filename")["text"]
    items = [{"filename": f, "label": float(df["label"].iloc[i]) if has_labels else float("nan"), "text": tr[f]}
             for i, f in enumerate(df["filename"].astype(str))]
    print(f"data: {desc} -> {len(items)} clips, audio from audios/{split_name}")

    ds = GrammarDataset(items, os.path.join(root, "audios", split_name), targs["max_audio_sec"], train=False)
    collate = Collator(BertTokenizerFast.from_pretrained(BERT), targs["max_tokens"])
    loader = make_loader(ds, args.batch_size, False, args.num_workers, targs["seed"], collate)

    # ---- model: frozen encoders from the hub + trainable weights from the checkpoint
    model = GrammarScorer(targs["d"], targs["dropout"], ck["label_mean"])
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith(("w2v.", "bert.")) for k in missing), [k for k in missing if not k.startswith(("w2v.", "bert."))]
    model.to(device).eval()

    preds, ids = [], []
    with torch.no_grad():
        for b in loader:
            b = to_dev(b, device)
            preds.append(model(b["audio"], b["audio_lens"], b["input_ids"], b["attention_mask"]).float().cpu())
            ids += b["id"]
    p = torch.cat(preds).numpy()
    assert ids == df["filename"].astype(str).tolist(), "prediction order != file order"

    out = pd.DataFrame({"sample_id": ids,
                        "true_score": df["label"].values if has_labels else [""] * len(ids),
                        "pred_score": np.round(p, 4)})
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(out)} rows, pred range [{p.min():.3f}, {p.max():.3f}]")

    if has_labels:
        y = df["label"].to_numpy(dtype=float)
        rmse = float(np.sqrt(np.mean((p - y) ** 2)))
        pear = float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-8 else float("nan")
        base = float(np.sqrt(np.mean((y - ck["label_mean"]) ** 2)))
        print(f"Pearson={pear:.4f}  RMSE={rmse:.4f}  (mean-baseline RMSE={base:.4f})")
    else:
        print("no labels in this CSV -> metrics skipped (true_score left blank)")


if __name__ == "__main__":
    main()
