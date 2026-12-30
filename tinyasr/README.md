# TinyASR on a plain 8-core CPU (no GPU)

We benchmarked [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR), an en-ru-uk INT4 Zipformer speech-to-text model (Apache-2.0), on a CPU-only Linux box. Measured Dec 29, 2026.

**Short version:** 57.3x realtime at 4 threads, +94.5 MiB peak RAM for ASR + VAD (the ~100 MiB claim holds), 9.00% WER on clean LibriSpeech. 200ms streaming is 13.8x slower than file mode.

## Test setup

- **Hardware:** 8-core Intel Xeon (AVX-512 VNNI / AVX2), 15.6 GB RAM, Linux x86_64, no GPU
- **Software:** Rust 1.101.0, Python 3.12.16, numpy 2.6.0, jiwer 4.0.0, soundfile 0.14.0, tinyasr C API v10 (via ctypes)
- **Audio:** 8 LibriSpeech validation-clean English clips, 86.35 s total, 16 kHz mono FLAC audio with a .wav extension (included in `audio/`, see [Test audio](#test-audio-librispeech-cc-by-40))

## Results

### Size on disk

| File | Compressed | Uncompressed |
|---|---|---|
| en-ru-uk.tzf.gz (ASR) | 31.85 MiB | 36.49 MiB |
| silero_vad.onnx.gz (VAD) | 1.85 MiB | 2.10 MiB |
| tinylid.bin.gz (language ID) | 3.70 MiB | 4.24 MiB |
| tinypar.tpar.gz (paragraphs) | 0.68 MiB | 0.77 MiB |
| libtinyasr.so | | 1.6 MiB |
| **Total uncompressed** | | **~45.2 MiB** |

### Cold load time (5 runs)

| Component | Load time |
|---|---|
| ASR + VAD | 191.4 ms (+/- 7.7 ms) |
| tinypar | 3.2 ms |
| tinylid + VAD | 26.4 ms |

### Peak RSS (`/usr/bin/time -v`, isolated subprocesses)

| Process | Peak RSS | Delta |
|---|---|---|
| Baseline Python + NumPy | 33.0 MiB | |
| ASR + VAD, 29.4 s clip, 4 threads | 127.5 MiB | +94.5 MiB |
| Full stack (ASR + VAD + tinypar + tinylid) | 140.9 MiB | +108.0 MiB |

### Thread scaling (file mode, full context, beam=4, 1 warmup + 5 runs)

| Threads | Wall time | Realtime factor | Speedup |
|---|---|---|---|
| 1 | 3.169 s | 27.2x | 1.00x |
| 2 | 2.101 s | 41.1x | 1.51x |
| 4 | 1.507 s | 57.3x | 2.10x |
| 8 | 1.337 s | 64.6x | 2.37x |

Outputs are bit-identical across 1, 2, 4, and 8 threads.

### Decoding modes (4 threads, 1 warmup + 5 runs)

| Mode | Wall time | Realtime factor | WER | CER |
|---|---|---|---|---|
| File, beam=4 (full context) | 1.467 s | 58.8x | 9.00% | 3.47% |
| File, beam=1 (greedy) | 1.142 s | 75.6x | 11.00% | 4.02% |
| Streaming session, beam=4, 200 ms chunks | 20.259 s | 4.3x | 9.00% | 3.47% |

The 4-thread file-mode speed is 57.3x in the thread sweep and 58.8x here because these are separate timed runs.

### Noise robustness (synthetic Gaussian noise, 4 threads, beam=4)

| Condition | Realtime factor | WER | CER |
|---|---|---|---|
| Clean | 58.8x | 9.00% | 3.47% |
| 20 dB SNR | 53.2x | 9.50% | 4.11% |
| 10 dB SNR | 60.7x | 14.00% | 6.03% |
| 5 dB SNR | 68.9x | 17.50% | 9.13% |

### Spoken language ID (tinylid, candidates en/ru/uk)

| Metric | Result |
|---|---|
| Accuracy | 8/8 (100%) |
| Mean confidence | 0.781 |
| Mean latency | 127.6 ms/clip |
| Latency range | 40-50 ms on 5 s clips, 481 ms on the 29.4 s clip |

## The Catch

1. **No pip package.** You have to build the Rust library from source. It fails on Debian/Ubuntu's system rustc 1.85.1 with 178 compile errors and needs rustc >= 1.86 via rustup. Cloning the GitHub repo directly pulls ~1.5 GB of all 38 language packs unless you sparse-checkout and fetch one `.tzf.gz` from Hugging Face.
2. **About half the headline speed on x86 Xeon, and thread scaling flattens past 4 threads.** 57.3x at 4 threads (vs 120x claimed on Apple M5 Pro). Going from 4 to 8 threads only gains 12.7% (64.6x).
3. **200 ms streaming is 13.8x slower than file mode** (4.3x vs 58.8x realtime) because streaming re-decodes open sentences on the calling thread.
4. **Clean WER is 9.00%.** Part of that is TinyASR writing "Mr." where LibriSpeech spells "Mister", plus misses on rare proper nouns ("Linnell's" -> "Lynell's", "roast beef" -> "rose beef"). It rises to 17.50% at 5 dB SNR.

## Reproduce

```bash
# 1. Rust >= 1.86 via rustup (system rustc 1.85.1 fails to build)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
rustup default stable

# 2. Source only, without the ~1.5 GB of language packs
git clone --filter=blob:none --sparse https://github.com/dkaraush/tinyasr tinyasr_src
git -C tinyasr_src sparse-checkout set src include
# Cargo.toml only builds rlib + staticlib, so ask for the shared library explicitly
cargo rustc --release --features c-api --crate-type cdylib --manifest-path tinyasr_src/Cargo.toml
#   -> tinyasr_src/target/release/libtinyasr.so

# 3. One language pack + helper models from Hugging Face
pip install -U huggingface_hub
hf download TelegramMessenger/TinyASR \
  models/en-ru-uk.tzf.gz models/silero_vad.onnx.gz models/tinylid.bin.gz models/tinypar.tpar.gz \
  --local-dir models
# The Hugging Face repo keeps these files under models/, so they land in models/models/.
# Move them up into models/ before decompressing:
mv models/models/en-ru-uk.tzf.gz models/models/silero_vad.onnx.gz \
   models/models/tinylid.bin.gz models/models/tinypar.tpar.gz models/
rmdir models/models
gunzip -k models/*.gz

# 4. Python env + benchmark
python3.12 -m venv .venv && . .venv/bin/activate
pip install numpy==2.6.0 jiwer==4.0.0 soundfile==0.14.0
python benchmark.py   # prints a summary and writes results.json
```

The eight test clips and their reference transcripts are already in `audio/`, so no separate audio download is needed.

## Files

| Path | What it is |
|---|---|
| `benchmark.py` | Full benchmark: load time, peak RSS, threads, modes, noise, language ID |
| `results.json` | Raw results from our run |
| `audio/` | The 8 LibriSpeech clips (16 kHz mono FLAC audio with a .wav extension, about 1.7 MB, included) + `manifest.json` with reference transcripts |
| `models/` | Model files (download with step 3, not included) |

## Links and license

- Model: https://huggingface.co/TelegramMessenger/TinyASR
- Code: https://github.com/dkaraush/tinyasr
- TinyASR is released under the **Apache-2.0** license.

### Test audio: LibriSpeech (CC BY 4.0)

The eight clips in `audio/` (`librispeech_00.wav` to `librispeech_07.wav`) are English clips from the LibriSpeech ASR corpus, "clean" validation split. Reference transcripts in `audio/manifest.json` are the LibriSpeech transcripts.

- Source: LibriSpeech ASR corpus, https://www.openslr.org/12 (derived from LibriVox audiobooks)
- Citation: V. Panayotov, G. Chen, D. Povey, S. Khudanpur, "Librispeech: an ASR corpus based on public domain audio books," ICASSP 2015.
- License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- Files: 16 kHz mono FLAC audio, saved with `.wav` filenames. The benchmark reads them with `soundfile`, which detects the FLAC format.

---

From Chakkde AI News: free local AI tools and open models tested on a plain CPU, with real numbers and the catch.
[Get the next test in your inbox](https://chakkde.com/subscribe/?utm_source=github&utm_medium=referral&utm_campaign=academic_jan2027&utm_content=notebook1)
