# Spoken Grammar Scoring (SHL assignment)

PyTorch pipeline that scores the grammar of spoken English (1–5) from an audio clip and its transcript.
Frozen **wav2vec2-base** + frozen **bert-base-uncased** → learnable softmax layer mixes →
audio Transformer layer / text BiGRU → text-to-audio cross-attention → three-way gated fusion → MLP head.

Trained on an **RTX 4060 Laptop GPU**; a **CPU run is verified** (`--device cpu`, see below). Runs on Windows.

## Files
| File | Purpose |
|---|---|
| `train.py` | Single-file training: data, model, optimizer, schedule, metrics, checkpoint, `--selfcheck` |
| `test.py` | Inference: loads `best.pt`, prints Pearson + RMSE, writes `preds.csv` in file order |
| `transcribe.py` | One-off Whisper-small transcription → `transcripts.csv` (the dataset ships no transcripts) |
| `verify_transcripts.py` | Checks on the transcripts (long-form not cut at 30 s, empties, loops, determinism) |
| `audit_data.py` | Dataset audit (real container/codec, sample rate, channels, duration, labels, overlap) → `audit_report.csv` |
| `transcripts.csv`, `split.csv` | Generated transcripts; stratified train/val split used for training |
| `best.pt` | Best-validation-RMSE checkpoint (trainable weights + args only, ~3 MB) |
| `train_log.txt`, `preds.csv`, `test_preds.csv` | Training log and predictions |

## How to run
```bash
pip install -r requirements.txt
# put the unzipped data at "dataset 1/dataset/{csvs,audios}" (or pass --data_root)

python audit_data.py                      # optional: verify the data
python transcribe.py                      # -> transcripts.csv (GPU ~2.5 min; resumable)
python verify_transcripts.py              # optional checks
python train.py --selfcheck               # assertions on one real batch
python train.py                           # 15 epochs, GPU if present
python train.py --device cpu --limit 8 --max_audio_sec 10 --epochs 1   # quick CPU run
python test.py                            # validation split -> metrics + preds.csv
python test.py --csv test.csv --out test_preds.csv                     # unlabelled test set
```
Key flags: `--max_audio_sec 60 --epochs 15 --batch_size 4 --seed 42 --lr_seq 1e-4 --lr_head 1e-3
--w_l1 0.3 --w_mse 0.7 --num_workers 2 --limit N --no_aug --device {auto,cpu,cuda}`.
Model weights are cached in `./hf_cache` (`HF_HOME` defaults there).

## Data issues found by the audit, and how each is handled
The spec says mono 16 kHz WAV, integer labels, transcripts. `audit_data.py` (probing the bytes with FFmpeg's libavformat via PyAV; `ffprobe` is used if on PATH) found:

| Spec claim | Reality | Handling |
|---|---|---|
| `.wav` files | **25/100 are MP4/AAC** with a `.wav` extension | PyAV decoder reads any container; no conversion |
| 16 kHz | only 12/100; others 8 / 22.05 / 44.1 / 48 kHz | PyAV `AudioResampler` → 16 kHz in `load_audio` |
| mono | 9/100 stereo | same resampler downmixes. Note: PyAV returns packed stereo as `(1, 2N)`; a naive `mean(0)` would interleave L/R (bug caught in testing, fixed) |
| ≤ 60 s | 23.8–61.0 s (40 clips 60.0–60.2 s, 3 clips ~61 s) | truncate to `--max_audio_sec` |
| integer labels | 22/68 are half-steps (1.0–5.0 in 0.5) | kept as float regression targets |
| transcripts | **none** in the CSVs | Whisper-small transcripts (`transcribe.py`) |
| labelled test set | `test.csv` has **no labels** | metrics on a stratified 20% validation split of `train.csv`; test set gets predictions only |
| — | `audio_160` + 3 more ids appear in both train and test | different recordings (bytes differ, envelope correlation ≈ unrelated pair). Possibly same speaker — not verified |

Label distribution (train): `{1.0:1, 1.5:1, 2.0:15, 2.5:12, 3.0:25, 3.5:7, 4.0:2, 4.5:2, 5.0:3}`, mean 2.85, std 0.80.

### Transcription
HF Whisper-small, fp16 on GPU, `language="en"`, `task="transcribe"`, greedy (`num_beams=1`, `do_sample=False`), no temperature fallback, sequential long-form decoding (`truncation=False`, `return_timestamps=True`) so clips up to 61 s are transcribed in full.
`text` = lowercased, punctuation stripped, in-word apostrophes kept (`it's` ≠ `its`).
Checks: `audio_275` (60.1 s) ends with “lively and loud scene” (nothing cut at 30 s); 0 empty transcripts; words/sec of >50 s clips (1.74) ≈ overall (1.83); identical output on re-run.
Chosen over `wav2vec2-base-960h` CTC after a side-by-side test: CTC garbled high-scored speakers into pseudo-errors (“plat round”, “this cool”, “teatres”), which would look like bad grammar to BERT. Whisper kept real errors (“if a market crowded”, “the the”) and mostly drops fillers.

## Model (as specified)
- **Audio**: wav2vec2-base frozen (`requires_grad=False`, `no_grad`, kept in `eval()` by overriding `train()`), softmax-weighted sum of all 13 hidden states (one scalar per layer, init 0) → Linear(768→d) → 1 `TransformerEncoderLayer` (4 heads, `src_key_padding_mask`) → masked attention pooling → **a**. Frame mask from true sample lengths via `_get_feat_extract_output_lengths`.
- **Text**: bert-base-uncased frozen, same 13-layer softmax mix → Linear(768→d) → BiGRU (hidden d/2) on **packed** sequences → [masked mean ; masked max] → Linear → **t**.
- **Cross**: `MultiheadAttention(d, 4)`, queries = text sequence, keys/values = audio sequence, `key_padding_mask` = audio pads; residual + LayerNorm; masked mean over real tokens → **c**.
- **Fusion**: `Linear(3d→3d)` on `[a;t;c]` → view `(B,3,d)` → softmax over the 3 sources (sums to 1 per dimension) → weighted sum.
- **Head**: MLP → `1 + 4·sigmoid(x)`, so predictions are strictly in (1, 5).
- d = 128, dropout 0.2 (only ~55 training clips). Frozen 203.9 M params, trainable 0.73 M.

## Training
- Loss = `0.3·L1 + 0.7·MSE` (MSE matches the RMSE metric; L1 is less sensitive to noisy half-point labels). All three terms printed per epoch.
- AdamW, weight decay 0.01, 4 groups: sequence layers `lr 1e-4` (decay / no-decay) and layer scalars + gate + head `lr 1e-3` (decay / no-decay). No decay on all biases (incl. GRU `bias_*`, attention `in_proj_bias`), LayerNorm and the layer scalars. Every trainable parameter is asserted to be in exactly one group.
- Linear warmup (10% of steps) + cosine, stepped per optimizer step. Grad norm = value returned by `clip_grad_norm_(max_norm=1.0)`.
- Data: lazy per-sample loading; truncate → (train) gain U(−6, 6) dB → (train) Gaussian noise at SNR U(15, 30) dB from post-gain power → zero-mean/unit-variance. torch RNG only; seeded DataLoader generator + `worker_init_fn`.
- Validation: stratified 20% of `train.csv` on bins (≤2, 2.5, 3, ≥3.5), seed 42 → 55 train / 13 val, saved to `split.csv`. Pearson and RMSE over all validation predictions; mean-baseline RMSE printed alongside.

## Deviations and choices
1. Parts the spec does not place (attention-pooling scorer, text-pool `Linear(2d→d)`, cross-attention LayerNorm) are in the **sequence-layer** LR group.
2. wav2vec2-base gets **no `attention_mask`** (HF guidance for this GroupNorm variant), so zero padding slightly shifts frozen features of shorter clips in a batch; everything trainable is masked exactly (see self-check).
3. Final head weight initialised to **zero** so the first prediction exactly equals the train-label mean (gradients still reach every parameter — self-check).
4. Grad norm reported as the epoch **mean and max** of per-step pre-clip norms.
5. `--lr_seq 1e-4` instead of the spec’s example 1e-5: the d=128 layers start from scratch and get only ~210 steps.
6. `--limit N` caps both train and val at N clips. Validation is 13 clips (per-bin rounding).
7. `test.py` imports the model/data classes from `train.py` so inference is guaranteed to use the same architecture and preprocessing.
8. Transcripts cover the full clip; with `--max_audio_sec` < 60 the text includes speech the audio stream does not hear (default 60 avoids this).

## Self-check (`python train.py --selfcheck`, real data) — all passed
- encoders frozen and in `eval()` after `model.train()`; no grads reach them; every trainable param gets a grad
- outputs in [1, 5]; initial prediction = train-label mean (2.8182)
- gate weights sum to 1 over the 3 sources; both 13-layer softmaxes sum to 1
- audio frame mask: longest clip 2999 real frames; shorter 1188 real + 1811 pad
- **padding invariance**: filling padded frames/tokens with ×100 random garbage leaves the output unchanged (1.16636 vs 1.16636) → masks and GRU packing are correct
- validation sample identical twice; training sample differs (augmentation on)
- `--num_workers 2`: 16 (gain, SNR) draws across 2 workers, no repeats; same seed reproduces the first batches exactly; different seed differs

CPU run (`--device cpu --limit 8 --max_audio_sec 10 --epochs 1`): completed in 53 s with 2 workers, printed all four parameter groups, losses, grad norm and metrics, saved a checkpoint.

## Results
`python train.py` on the RTX 4060 (15 epochs, 210 optimizer steps, ~13 min). Full log: `train_log.txt`.

| | Pearson | RMSE |
|---|---|---|
| Predict train mean (baseline) | — | 0.8957 |
| Epoch 1 | 0.4290 | 0.8946 |
| **Best: epoch 9 (`best.pt`)** | **0.7311** | **0.6653** |
| Epoch 15 (last) | 0.7511 | 0.6825 |

- `python test.py` reproduces the best epoch exactly: Pearson 0.7311, RMSE 0.6653. Writes 13 rows to `preds.csv` in `train.csv` order, and the labels match `train.csv`.
- `python test.py --device cpu` also matches (checked on an earlier checkpoint: 0.4237 / 0.8815 on CPU vs 0.4238 / 0.8815 in training, which is float rounding).
- `python test.py --csv test.csv --out test_preds.csv` writes 32 rows in `test.csv` order, `true_score` blank, predictions in [1.99, 3.60], metrics skipped.
- Train loss fell from 0.59 to 0.17 while validation RMSE levelled off around 0.67–0.69 after epoch 9. That points to the start of overfitting on 55 clips.
- Pre-clip grad norm rose from about 0.9 to 5–11 on average (max 20.4) once the learning rate peaked. `clip_grad_norm_(1.0)` held it, and validation still improved, but a lower `--lr_head` would be worth trying.

### Learning-rate experiment
Pre-clip grad norms in the main run reached 20.4, so I re-ran with a lower head LR:
`python train.py --lr_head 3e-4 --epochs 10 --ckpt best_lrhead3e-4.pt` (log: `train_log_lrhead3e-4.txt`).

| | `--lr_head 1e-3`, 15 ep (submitted `best.pt`) | `--lr_head 3e-4`, 10 ep |
|---|---|---|
| Best val RMSE | **0.6653** (ep 9) | 0.7837 (ep 8) |
| Best val Pearson | **0.7311** | 0.5722 |
| Peak / peak-epoch mean grad norm (pre-clip) | 20.4 / 11.3 | **11.1 / 5.0** |
| Final train loss | 0.175 | 0.353 |

The lower LR halved the gradient norms but underfit: train loss stayed twice as high and val RMSE stalled at about 0.78 as the cosine schedule reached zero. The large norms in the main run were capped by `clip_grad_norm_(1.0)` and validation kept improving, so they were not destabilising training. Part of their growth is expected, because the head's final weight starts at zero. Caveat: this changed both the LR and the epoch count (140 vs 210 steps), and with 13 validation clips, differences under about 0.05 RMSE are noise. `best.pt` (lr_head 1e-3) stays the submitted model.

## Limitations
- 68 labelled clips; a 13-clip validation set makes RMSE/Pearson very noisy (±0.1 RMSE from split choice alone). No cross-validation.
- The best epoch was **picked on the same 13 validation clips it is reported on**, so 0.6653 / 0.7311 is optimistic. There is no separate labelled test set.
- Label imbalance: 37% of labels are 3.0 and only 7 clips are ≥ 4.0, so predictions bunch toward the mean. Validation predictions span only [2.15, 3.41], so the 4.5 and 5.0 clips are under-predicted.
- Text comes from ASR: Whisper can drop fillers or occasionally smooth a word (e.g. possible “will” → “would” in `audio_275`), which hides some grammar errors.
- Possible speaker overlap between train and test via shared ids (not verified).
- wav2vec2-base GroupNorm makes frozen features slightly batch-padding dependent (see deviation 2).

## AI tools
Built with Claude (Claude Code desktop app). The full exported session is in [`ai_session/claude_code_session.jsonl`](ai_session/claude_code_session.jsonl): one JSON object per message, including tool calls and their outputs. The email address is redacted.
All AI-written code was checked: dataset audit against the spec, loader compared against an independent `soundfile` path (caught a stereo-interleaving bug), ASR compared on real clips, transcript checks, and the `--selfcheck` assertions above.
