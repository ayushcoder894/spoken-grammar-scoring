"""Sanity checks on transcripts.csv (run after transcribe.py).

1. audio_275 (60.1 s) must end with "lively and loud scene"  -> long-form not cut at 30 s
2. empty transcripts
3. 3 lowest- and 3 highest-scored train transcripts
4. words/sec per clip: a 30 s cut would halve the rate on ~60 s clips; also flags outliers
5. repetition loops (classic Whisper long-form hallucination)
6. determinism: re-transcribe 2 clips and compare exactly with the stored raw_text
"""
import os
from collections import Counter

import pandas as pd

ROOT = os.path.join("dataset 1", "dataset")
tr = pd.read_csv("transcripts.csv", keep_default_na=False)
aud = pd.read_csv("audit_report.csv")  # durations from audit_data.py
aud["filename"] = aud["file"].str.replace(r"\.wav$", "", regex=True)
tr = tr.merge(aud[["split", "filename", "duration_s"]], on=["split", "filename"], how="left")
labels = pd.read_csv(os.path.join(ROOT, "csvs", "train.csv"))
tr = tr.merge(labels, on="filename", how="left")
tr.loc[tr.split == "test", "label"] = float("nan")  # audio_160 exists in both splits; test has no label
ok = True

# 1
t275 = tr.query("split == 'train' and filename == 'audio_275'").iloc[0]
p = t275.text.endswith("lively and loud scene")
ok &= p
print(f"[{'PASS' if p else 'FAIL'}] audio_275 ({t275.duration_s:.1f}s) ends with 'lively and loud scene': ...{t275.text[-60:]!r}")

# 2
empty = tr[tr.text.str.strip() == ""]
ok &= len(empty) == 0
print(f"[{'PASS' if len(empty) == 0 else 'FAIL'}] empty transcripts: {len(empty)} {empty[['split', 'filename']].values.tolist()}")

# 4
tr["words"] = tr.text.str.split().str.len()
tr["wps"] = tr.words / tr.duration_s
long, short = tr[tr.duration_s > 50], tr[tr.duration_s <= 35]
r = tr[["words", "duration_s"]].corr().iloc[0, 1]
print(f"\n[INFO] words/sec: median={tr.wps.median():.2f}  clips >50s median={long.wps.median():.2f} (n={len(long)})  "
      f"clips <=35s median={short.wps.median():.2f} (n={len(short)})  corr(words, duration)={r:.2f}")
odd = tr[(tr.wps < 0.8) | (tr.wps > 4.0)]
print(f"[{'PASS' if odd.empty else 'WARN'}] wps outliers (<0.8 or >4.0): "
      f"{odd[['split', 'filename', 'duration_s', 'words']].values.tolist() or 'none'}")

# 5
def max_ngram_repeat(text, n=4):
    w = text.split()
    c = Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return max(c.values(), default=0), " ".join(max(c, key=c.get)) if c else ""

tr[["rep4", "rep4_ngram"]] = tr.text.apply(lambda s: pd.Series(max_ngram_repeat(s)))
loops = tr[tr.rep4 >= 4]
print(f"[{'PASS' if loops.empty else 'WARN'}] 4-gram repeated >=4x (possible loop): "
      f"{loops[['split', 'filename', 'rep4', 'rep4_ngram']].values.tolist() or 'none'}")

# 3
lab = tr[tr.split == "train"].sort_values("label", kind="stable")
for name, rows in [("LOWEST", lab.head(3)), ("HIGHEST", lab.tail(3).iloc[::-1])]:
    print(f"\n=== 3 {name}-scored ===")
    for _, x in rows.iterrows():
        print(f"- {x.filename} label={x.label} ({x.duration_s:.0f}s, {x.words} words, {x.wps:.2f} w/s)\n  {x.raw_text}")

# 6
print("\n[....] determinism: re-transcribing 2 clips ...")
import torch
from transcribe import MODEL, load_audio, transcribe
from transformers import WhisperForConditionalGeneration, WhisperProcessor

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dt = torch.float16 if dev.type == "cuda" else torch.float32
proc = WhisperProcessor.from_pretrained(MODEL)
model = WhisperForConditionalGeneration.from_pretrained(MODEL, dtype=dt).to(dev).eval()
for split, name in [("train", "audio_275"), ("train", "audio_362")]:
    again = transcribe(load_audio(os.path.join(ROOT, "audios", split, f"{name}.wav")), proc, model, dev, dt)
    stored = tr.query("split == @split and filename == @name").raw_text.iloc[0]
    same = again == stored
    ok &= same
    print(f"[{'PASS' if same else 'FAIL'}] {split}/{name} identical on re-run" + ("" if same else f"\n  stored: {stored}\n  again : {again}"))

print("\nALL HARD CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
