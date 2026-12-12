"""Audit the SHL grammar dataset before trusting the spec.

Spec claims: mono 16 kHz .wav (<= 60 s), integer labels 1-5, transcripts available.
For every audio file this reports the REAL container/codec (probed from the bytes,
not the extension), sample rate, channels and duration, then label distribution,
CSV <-> file consistency and train/test overlap (exact name, shared base id, identical bytes).

Probing: uses `ffprobe` if it is on PATH; otherwise PyAV, which wraps the same
FFmpeg libavformat/libavcodec probing that ffprobe uses.

Usage: python audit_data.py [--root "dataset 1/dataset"] [--out audit_report.csv]
"""
import argparse, hashlib, json, os, re, shutil, subprocess
from collections import Counter

import pandas as pd


def probe_ffprobe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    a = next(s for s in j["streams"] if s["codec_type"] == "audio")
    return dict(container=j["format"]["format_name"], codec=a["codec_name"],
                sample_rate=int(a["sample_rate"]), channels=int(a["channels"]),
                duration_s=float(j["format"]["duration"]),
                n_video_streams=sum(s["codec_type"] == "video" for s in j["streams"]))


def probe_pyav(path):
    import av
    with av.open(path) as c:
        a = c.streams.audio[0]
        dur = c.duration / 1e6 if c.duration else float(a.duration * a.time_base)
        return dict(container=c.format.name, codec=a.codec_context.name,
                    sample_rate=a.rate, channels=a.channels, duration_s=dur,
                    n_video_streams=len(c.streams.video))


def magic(path):
    h = open(path, "rb").read(12)
    if h[:4] == b"RIFF" and h[8:12] == b"WAVE": return "RIFF/WAVE"
    if h[4:8] == b"ftyp": return "ISO-BMFF(mp4)"
    return h[:12].hex()


def md5(path):
    m = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): m.update(chunk)
    return m.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join("dataset 1", "dataset"))
    ap.add_argument("--out", default="audit_report.csv")
    args = ap.parse_args()

    use_ffprobe = shutil.which("ffprobe") is not None
    probe = probe_ffprobe if use_ffprobe else probe_pyav
    print(f"probe backend: {'ffprobe' if use_ffprobe else 'PyAV (FFmpeg libavformat; ffprobe not on PATH)'}")

    rows, csvs = [], {}
    for split in ["train", "test"]:
        df = pd.read_csv(os.path.join(args.root, "csvs", f"{split}.csv"))
        csvs[split] = df
        adir = os.path.join(args.root, "audios", split)
        files = sorted(os.listdir(adir))
        stems = {os.path.splitext(f)[0] for f in files}
        names = set(df["filename"].astype(str))

        print(f"\n=== {split}: csv rows={len(df)} columns={df.columns.tolist()} audio files={len(files)}")
        print(f"  in csv, no file: {sorted(names - stems) or 'none'}")
        print(f"  file, not in csv: {sorted(stems - names) or 'none'}")
        print(f"  duplicate csv rows: {int(df['filename'].duplicated().sum())}")
        print(f"  extensions: {dict(Counter(os.path.splitext(f)[1] for f in files))}")
        print(f"  transcript-like column present: "
              f"{[c for c in df.columns if re.search('text|transcript|sentence', c, re.I)] or 'NO'}")

        for f in files:
            p = os.path.join(adir, f)
            try:
                info, err = probe(p), ""
            except Exception as e:
                info, err = {}, f"{type(e).__name__}: {e}"[:120]
            rows.append(dict(split=split, file=f, ext=os.path.splitext(f)[1], magic=magic(p),
                             size_kb=round(os.path.getsize(p) / 1024), md5=md5(p), error=err, **info))

    rep = pd.DataFrame(rows)
    rep.to_csv(args.out, index=False)

    print("\n=== per-file table (first 10; full table in", args.out, ")")
    cols = ["split", "file", "magic", "container", "codec", "sample_rate", "channels", "duration_s"]
    print(rep[cols].head(10).to_string(index=False))

    print("\n=== format summary (container, codec, sample_rate, channels) -> count")
    print(rep.groupby(["container", "codec", "sample_rate", "channels"]).size().to_string())
    if rep["error"].astype(bool).any():
        print("\nPROBE ERRORS:\n", rep[rep["error"].astype(bool)][["split", "file", "error"]].to_string(index=False))

    d = rep["duration_s"]
    print(f"\n=== duration: min={d.min():.2f}s  median={d.median():.2f}s  max={d.max():.2f}s  "
          f"mean={d.mean():.2f}s  >60s: {int((d > 60).sum())}  <5s: {int((d < 5).sum())}")

    print("\n=== spec checks (claim -> files violating it)")
    checks = {
        "extension .wav is really RIFF/WAVE": rep["magic"] != "RIFF/WAVE",
        "codec is PCM": ~rep["codec"].astype(str).str.startswith("pcm"),
        "sample rate 16000": rep["sample_rate"] != 16000,
        "mono": rep["channels"] != 1,
        "duration <= 60 s": rep["duration_s"] > 60,
    }
    for name, bad in checks.items():
        print(f"  {name:38s}: {int(bad.sum()):3d}/{len(rep)} violate")

    y = csvs["train"]["label"]
    print(f"\n=== train labels: dtype={y.dtype} n={len(y)} mean={y.mean():.3f} std={y.std(ddof=0):.3f} "
          f"range=[{y.min()}, {y.max()}]")
    print("  distribution:", y.value_counts().sort_index().to_dict())
    print(f"  integer-valued: {int((y % 1 == 0).sum())}/{len(y)}   non-integer: {int((y % 1 != 0).sum())}")
    print(f"  test.csv has labels: {'label' in csvs['test'].columns}")

    print("\n=== train/test overlap")
    tr, te = set(csvs["train"]["filename"]), set(csvs["test"]["filename"])
    print(f"  exact filename in both: {sorted(tr & te) or 'none'}")
    base = lambda s: re.sub(r"^(audio_\d+)_\d+$", r"\1", s)  # audio_16_1 -> audio_16; audio_16 unchanged
    groups = {}
    for split, names in [("train", tr), ("test", te)]:
        for s in names: groups.setdefault(base(s), []).append(f"{split}:{s}")
    cross = {b: v for b, v in groups.items()
             if any(x.startswith("train:") for x in v) and any(x.startswith("test:") for x in v)}
    print(f"  base ids spanning train+test (same recording id, maybe same speaker): {len(cross)}")
    for b, v in sorted(cross.items()): print(f"    {b}: {v}")
    dup = rep[rep.duplicated("md5", keep=False)].sort_values("md5")
    print(f"  identical file bytes: {dup[['split', 'file']].values.tolist() if len(dup) else 'none'}")


if __name__ == "__main__":
    main()
