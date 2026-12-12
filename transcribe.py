"""Transcribe every clip with HF Whisper-small -> transcripts.csv (resumable).

- Audio: verified PyAV loader (handles MP4/AAC disguised as .wav, any rate, packed stereo).
- FULL clip is transcribed. Clips run up to 61 s, but Whisper sees 30 s windows, so
  for >30 s we use Whisper's *sequential long-form* decoding: the processor keeps the
  whole log-mel (truncation=False) and generate(return_timestamps=True) slides the
  30 s window forward to the last predicted timestamp. Nothing is cut at 30 s.
- Deterministic: greedy (num_beams=1, do_sample=False), no temperature fallback,
  no conditioning on previous windows, batch size 1 (no cross-sample padding effects).
- Resumable: rows are appended + flushed one at a time; on restart, (split, filename)
  pairs already in the CSV are skipped.

Output columns: split, filename, raw_text, text (lowercased, punctuation stripped;
in-word apostrophes kept so "it's" != "its", which matters for grammar).

Usage: python transcribe.py [--root "dataset 1/dataset"] [--out transcripts.csv] [--limit N]
"""
import argparse, csv, os, re, time

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))

import av
import numpy as np
import pandas as pd
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

SR = 16000
MODEL = "openai/whisper-small"
FIELDS = ["split", "filename", "raw_text", "text"]


def load_audio(path, sr=SR):
    """Any container/codec/rate/channels -> mono float32 at `sr`.
    PyAV's resampler does downmix + resample; it also handles packed (interleaved)
    stereo correctly, unlike a naive to_ndarray().mean(0)."""
    rs = av.AudioResampler(format="flt", layout="mono", rate=sr)
    out = []
    with av.open(path) as c:
        for fr in c.decode(c.streams.audio[0]):
            for o in rs.resample(fr):
                out.append(o.to_ndarray().reshape(-1))
        for o in rs.resample(None):  # flush resampler tail
            out.append(o.to_ndarray().reshape(-1))
    return np.concatenate(out)


def normalize(s):
    s = s.lower().replace("’", "'").replace("‘", "'")
    s = re.sub(r"[^\w\s']|_", " ", s)          # drop punctuation (hyphens -> space)
    s = re.sub(r"(?<![a-z0-9])'|'(?![a-z0-9])", " ", s)  # keep only in-word apostrophes
    return re.sub(r"\s+", " ", s).strip()


@torch.inference_mode()
def transcribe(wav, processor, model, device, dtype):
    # Keep the full log-mel; pad only if shorter than one 30 s window.
    feats = processor(wav, sampling_rate=SR, return_tensors="pt", truncation=False,
                      padding="longest", return_attention_mask=True)
    if feats.input_features.shape[-1] < 3000:  # < 30 s: standard short-form input
        feats = processor(wav, sampling_rate=SR, return_tensors="pt", return_attention_mask=True)
    ids = model.generate(
        input_features=feats.input_features.to(device, dtype),
        attention_mask=feats.attention_mask.to(device),
        language="en", task="transcribe",
        do_sample=False, num_beams=1,           # greedy -> deterministic
        return_timestamps=True,                 # required for long-form; harmless for short
        condition_on_prev_tokens=False,         # each window decoded independently
    )
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join("dataset 1", "dataset"))
    ap.add_argument("--out", default="transcripts.csv")
    ap.add_argument("--limit", type=int, default=0, help="stop after N new clips (testing resume)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}) dtype={dtype}")

    jobs = []
    for split in ["train", "test"]:
        df = pd.read_csv(os.path.join(args.root, "csvs", f"{split}.csv"))
        jobs += [(split, f) for f in df["filename"].astype(str)]

    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out, keep_default_na=False)
        done = set(zip(prev["split"], prev["filename"].astype(str)))
    todo = [j for j in jobs if j not in done]
    print(f"{len(jobs)} clips total, {len(done)} already done, {len(todo)} to transcribe")
    if not todo:
        return

    processor = WhisperProcessor.from_pretrained(MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL, dtype=dtype).to(device).eval()

    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, quoting=csv.QUOTE_ALL)
        if new_file:
            w.writeheader()
        t0 = time.perf_counter()
        for i, (split, name) in enumerate(todo, 1):
            wav = load_audio(os.path.join(args.root, "audios", split, f"{name}.wav"))
            raw = transcribe(wav, processor, model, device, dtype)
            w.writerow({"split": split, "filename": name, "raw_text": raw, "text": normalize(raw)})
            fh.flush()
            os.fsync(fh.fileno())
            print(f"[{i}/{len(todo)}] {split}/{name} {len(wav)/SR:5.1f}s -> {len(raw.split()):3d} words "
                  f"({time.perf_counter()-t0:.0f}s elapsed)")
            if args.limit and i >= args.limit:
                print(f"--limit {args.limit} reached, stopping (rerun to resume)")
                break


if __name__ == "__main__":
    main()
