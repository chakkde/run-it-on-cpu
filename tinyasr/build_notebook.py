#!/usr/bin/env python3
"""Build tinyasr_cpu_benchmark.ipynb, the first Chakkde AI News "Paper / Release to Runnable on CPU" notebook.

Usage:
    python3 build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace tinyasr_cpu_benchmark.ipynb   # optional: run it
"""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "tinyasr_cpu_benchmark.ipynb"
SUBSCRIBE_URL = ("https://chakkde.com/subscribe/?utm_source=github&utm_medium=referral"
                 "&utm_campaign=academic_jan2027&utm_content=notebook1")

cells = []


def md(src):
    cells.append(new_markdown_cell(src.strip("\n")))


def code(src):
    cells.append(new_code_cell(src.strip("\n")))


# --------------------------------------------------------------------------------------------
# 1. Title & overview
# --------------------------------------------------------------------------------------------
md(r'''
# TinyASR on a Plain 8-Core CPU: Reproducible Benchmark & The Catch

**Chakkde AI News: Paper / Release to Runnable on CPU, Notebook #1** · [chakkde.com](https://chakkde.com)

For CS students and data scientists who want to check a release against its own claims before building on it. Every number below comes from `results.json` (written by `benchmark.py` in this folder), and the notebook also **runs TinyASR live** through `ctypes`, so you can check the numbers on your own machine.

## The release

| | |
|---|---|
| **Model** | [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) |
| **Code** | [github.com/dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) (Apache-2.0) |
| **Architecture** | INT4-quantized Zipformer transducer, Rust library with a C API |

### What it claims
- **~30-38 MiB** INT4 Zipformer models covering **75 languages**
- **~100 MiB RAM** in use
- **~120x realtime** on an Apple M5 Pro with 4 threads
- **Zero external Rust dependencies**
- Built in: **Silero VAD**, **punctuation and capitalization**, word timestamps, paragraph splitting (`tinypar`), and **spoken language ID** (`tinylid`)

### What this notebook tests on a plain 8-core Intel Xeon CPU (no GPU)
1. **Disk footprint**: gzipped vs uncompressed model files
2. **Cold load time**: ASR+VAD, `tinypar`, `tinylid` (mean ± std over 5 loads)
3. **Isolated peak RSS**: each configuration in its own subprocess, measured with `/usr/bin/time -v`
4. **Thread scaling**: 1 / 2 / 4 / 8 threads, plus a check that the output is bit-identical at every thread count
5. **Decoding modes** at 4 threads: file beam=4 vs greedy (beam=1) vs **200 ms streaming**, with throughput and WER/CER on **8 real LibriSpeech clips (86.35 s)**
6. **Noise robustness**: synthetic Gaussian noise at **20 / 10 / 5 dB SNR**
7. **Spoken LID** (`tinylid`): accuracy, confidence and latency

> **RTF convention:** we report realtime factor as **x realtime = audio seconds / wall-clock seconds**, so higher is faster. A value of 57x means one second of compute transcribes 57 seconds of audio.
''')

# --------------------------------------------------------------------------------------------
# 2. Setup
# --------------------------------------------------------------------------------------------
md(r'''
## 1. Setup (reproducible)

TinyASR has **no pip wheel**. You build the shared library from source with a recent Rust toolchain. The exact steps we used are below (also in the comments of the next cell). Run them from this notebook's folder.

```bash
# 1) Rust >= 1.86 through rustup (the distro's rustc 1.85.1 fails to build the crate)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env" && rustc --version          # must print >= 1.86

# 2) Sparse-clone the library (source + headers only; skips the large benchmark assets)
git clone --depth 1 --filter=blob:none --sparse https://github.com/dkaraush/tinyasr tinyasr_src
git -C tinyasr_src sparse-checkout set src include

# 3) Build libtinyasr.so with the C API (Cargo.toml only builds rlib + staticlib, so ask for cdylib)
cargo rustc --release --features c-api --crate-type cdylib --manifest-path tinyasr_src/Cargo.toml
#    -> tinyasr_src/target/release/libtinyasr.so

# 4) Download ONE language pack (en-ru-uk) plus VAD, tinypar and tinylid from Hugging Face, then unzip
uv pip install -U "huggingface_hub[cli]"
hf download TelegramMessenger/TinyASR \
   models/en-ru-uk.tzf.gz models/silero_vad.onnx.gz models/tinylid.bin.gz models/tinypar.tpar.gz \
   --local-dir models
# The Hugging Face repo keeps these files under models/, so they land in models/models/.
# Move them up into models/ before decompressing:
mv models/models/en-ru-uk.tzf.gz models/models/silero_vad.onnx.gz \
   models/models/tinylid.bin.gz models/models/tinypar.tpar.gz models/
rmdir models/models
for f in models/*.gz; do gunzip -kf "$f"; done          # keep .gz to measure the download size

# 5) Python deps
uv venv && source .venv/bin/activate
uv pip install numpy jiwer soundfile pandas matplotlib nbformat jupyter
python benchmark.py                                     # writes results.json (~2-3 min on 8 cores)
```

If `libtinyasr.so` lives somewhere else, set `TINYASR_LIB=/path/to/libtinyasr.so` before you start Jupyter.
''')

code(r'''
# --- Reproducible setup (run these in a shell; see the markdown cell above for details) ---
# curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y      # rustup, Rust >= 1.86
# git clone --depth 1 --filter=blob:none --sparse https://github.com/dkaraush/tinyasr tinyasr_src
# git -C tinyasr_src sparse-checkout set src include
# cargo rustc --release --features c-api --crate-type cdylib --manifest-path tinyasr_src/Cargo.toml
# hf download TelegramMessenger/TinyASR models/en-ru-uk.tzf.gz models/silero_vad.onnx.gz \
#     models/tinylid.bin.gz models/tinypar.tpar.gz --local-dir models
# mv models/models/en-ru-uk.tzf.gz models/models/silero_vad.onnx.gz \
#    models/models/tinylid.bin.gz models/models/tinypar.tpar.gz models/     # HF layout: models/models/
# rmdir models/models
# for f in models/*.gz; do gunzip -kf "$f"; done
# uv pip install numpy jiwer soundfile pandas matplotlib

# --- Live environment check ---
import ctypes
import os
import platform
from importlib import metadata
from pathlib import Path

import numpy as np

HERE = Path.cwd()
LIB_PATH = Path(os.environ.get("TINYASR_LIB", HERE / "tinyasr_src/target/release/libtinyasr.so"))


def display_path(p):
    """Path relative to this folder, or just the file name if it lives elsewhere."""
    p = Path(p).resolve()
    try:
        return p.relative_to(HERE.resolve()).as_posix()
    except ValueError:
        return p.name


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, val = line.partition(":")
            if key.strip() == "model name":
                return val.strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def ram_gib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return float("nan")


def ver(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "not installed"


tinyasr_ver = "library not built"
if LIB_PATH.exists():
    _lib = ctypes.CDLL(str(LIB_PATH))
    _lib.tinyasr_version.restype = ctypes.c_uint32
    tinyasr_ver = int(_lib.tinyasr_version())

print(f"CPU            : {cpu_model()}")
print(f"Logical cores  : {os.cpu_count()}")
print(f"RAM            : {ram_gib():.2f} GiB")
print(f"OS             : {platform.platform()}")
print(f"Python         : {platform.python_version()}")
for pkg in ("numpy", "jiwer", "soundfile", "pandas", "matplotlib"):
    print(f"{pkg:<15}: {ver(pkg)}")
print(f"tinyasr_version: {tinyasr_ver}   ({display_path(LIB_PATH)})")
''')

md(r'''
### ctypes bindings

A thin wrapper around `include/tinyasr.h`. File mode pushes the whole clip, calls finish, and drains the JSON word pieces (`{"text", "start", "end"}` in seconds). `beam=0` means the library default (4) and `beam=1` means greedy. Every later live cell reuses these helpers.
''')

code(r'''
import json
import time

import soundfile as sf

MODELS = HERE / "models"
ASR_PATH = MODELS / "en-ru-uk.tzf"
VAD_PATH = MODELS / "silero_vad.onnx"
SR = 16000
LANG = b"en"
ERR_LEN = 1024

LIVE = LIB_PATH.exists() and ASR_PATH.exists() and VAD_PATH.exists()
if not LIVE:
    print("Live cells will be skipped: build libtinyasr.so and download the models first (see Setup).")


def load_lib(path=LIB_PATH):
    lib = ctypes.CDLL(str(path))
    vp, cp, sz, u32 = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32
    fptr = ctypes.POINTER(ctypes.c_float)
    for name, res, args in [
        ("tinyasr_version", u32, []),
        ("tinyasr_load_file", vp, [cp, cp, cp, sz]),
        ("tinyasr_free", None, [vp]),
        ("tinyasr_set_threads", None, [vp, u32]),
        ("tinyasr_file_new", vp, [vp, cp, u32, cp, sz]),
        ("tinyasr_file_push", None, [vp, fptr, sz]),
        ("tinyasr_file_finish", None, [vp]),
        ("tinyasr_file_next", cp, [vp]),
        ("tinyasr_file_free", None, [vp]),
    ]:
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    return lib


def load_models(lib):
    err = ctypes.create_string_buffer(ERR_LEN)
    m = lib.tinyasr_load_file(str(ASR_PATH).encode(), str(VAD_PATH).encode(), err, ERR_LEN)
    if not m:
        raise RuntimeError(f"tinyasr_load_file failed: {err.value.decode(errors='replace')}")
    return m


def read_wav(path):
    """Any 16 kHz WAV -> contiguous mono float32 in [-1, 1]."""
    pcm, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: TinyASR expects {SR} Hz, got {sr} Hz "
                         f"(resample first, e.g. `ffmpeg -i in.wav -ar 16000 -ac 1 out.wav`)")
    return np.ascontiguousarray(pcm.mean(axis=1), dtype=np.float32)


def transcribe_file(lib, m, pcm, beam=0):
    """Full-context file mode. Returns the list of word dicts with timestamps."""
    err = ctypes.create_string_buffer(ERR_LEN)
    f = lib.tinyasr_file_new(m, LANG, beam, err, ERR_LEN)
    if not f:
        raise RuntimeError(f"tinyasr_file_new failed: {err.value.decode(errors='replace')}")
    words = []
    ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    try:
        lib.tinyasr_file_push(f, ptr, pcm.size)
        while (s := lib.tinyasr_file_next(f)):
            words.extend(json.loads(s))
        lib.tinyasr_file_finish(f)
        while (s := lib.tinyasr_file_next(f)):
            words.extend(json.loads(s))
    finally:
        lib.tinyasr_file_free(f)
    return words


def words_to_text(words):
    parts = []
    for w in words:
        t = w.get("text", "")
        if w.get("join") and parts:
            parts[-1] += t
        else:
            parts.append(t)
    return " ".join(" ".join(parts).split())
''')

# --------------------------------------------------------------------------------------------
# 3. Disk footprint & load
# --------------------------------------------------------------------------------------------
md(r'''
## 2. Disk footprint & cold model load

First the stored benchmark (`results.json`: file sizes, 5 cold loads per component), then a **live** load and transcription of `audio/librispeech_00.wav`.
''')

code(r'''
import pandas as pd
from IPython.display import display

pd.set_option("display.precision", 2)
MiB = 1024 ** 2

R = json.loads((HERE / "results.json").read_text())
print(f"results.json from {R['timestamp']} | {R['system']['cpu_model']} | "
      f"{R['system']['logical_cores']} cores | TinyASR v{R['system']['tinyasr_version']}")

roles = {"en-ru-uk.tzf": "ASR (en/ru/uk pack)", "silero_vad.onnx": "Silero VAD",
         "tinypar.tpar": "tinypar (paragraphs)", "tinylid.bin": "tinylid (spoken LID)"}
sizes = pd.DataFrame([
    {"file": name, "role": roles.get(name, ""),
     "download .gz (MiB)": v["gz_bytes"] / MiB,
     "uncompressed (MiB)": v["uncompressed_bytes"] / MiB}
    for name, v in R["system"]["model_files"].items()
]).set_index("file")
sizes.loc["TOTAL"] = ["", sizes["download .gz (MiB)"].sum(), sizes["uncompressed (MiB)"].sum()]
display(sizes)

ld = R["load"]
load_df = pd.DataFrame([
    {"component": "ASR + Silero VAD", "mean (ms)": ld["asr_vad_load_s"]["mean"] * 1e3,
     "std (ms)": ld["asr_vad_load_s"]["std"] * 1e3},
    {"component": "tinypar", "mean (ms)": ld["para_load_s"]["mean"] * 1e3,
     "std (ms)": ld["para_load_s"]["std"] * 1e3},
    {"component": "tinylid + Silero VAD", "mean (ms)": ld["lid_vad_load_s"]["mean"] * 1e3,
     "std (ms)": ld["lid_vad_load_s"]["std"] * 1e3},
]).set_index("component")
load_df["mean ± std"] = [f"{a:.1f} ± {b:.1f} ms" for a, b in zip(load_df["mean (ms)"], load_df["std (ms)"])]
print(f"\nCold load time ({len(ld['asr_vad_load_s']['runs'])} runs each); model languages: {ld['model_languages']}")
display(load_df)

# --- Live: load the models and transcribe one clip right here ---
manifest = {c["file"]: c for c in json.loads((HERE / "audio/manifest.json").read_text())}
if LIVE:
    lib = load_lib()
    t0 = time.perf_counter()
    m = load_models(lib)
    live_load_ms = (time.perf_counter() - t0) * 1e3
    lib.tinyasr_set_threads(m, 4)

    clip = "audio/librispeech_00.wav"
    pcm = read_wav(HERE / clip)
    transcribe_file(lib, m, pcm, 4)                     # warm-up (thread pool start-up)
    t0 = time.perf_counter()
    text = words_to_text(transcribe_file(lib, m, pcm, 4))
    wall = time.perf_counter() - t0
    stored = R["modes"]["file_beam4"]["transcripts"][0]["hypothesis"]
    print(f"\nLIVE  load ASR+VAD: {live_load_ms:.1f} ms | {clip}: {pcm.size / SR:.2f} s audio in "
          f"{wall * 1e3:.1f} ms -> {pcm.size / SR / wall:.1f}x realtime (4 threads, beam=4)")
    print(f"  REF : {manifest[clip]['reference']}")
    print(f"  HYP : {text}")
    print(f"  matches the stored benchmark transcript: {text == stored}")
else:
    print("\n(live transcription skipped: libtinyasr.so or models not found)")
''')

# --------------------------------------------------------------------------------------------
# 4. Peak RSS
# --------------------------------------------------------------------------------------------
md(r'''
## 3. Peak RAM: isolated subprocess RSS

Each configuration runs in a **fresh Python subprocess** under `/usr/bin/time -v`, loads its models, and transcribes the longest clip (29.4 s) at 4 threads. "Maximum resident set size" is the peak RSS of that process. The baseline is an empty Python + NumPy interpreter, so the delta is what TinyASR itself costs.
''')

code(r'''
rss = R["peak_rss"]
labels = {"baseline": "Baseline: Python + NumPy",
          "asr": "ASR + VAD",
          "full": "Full stack: ASR + VAD + tinypar + tinylid"}
rss_df = pd.DataFrame([
    {"configuration": labels[k],
     "peak RSS (MiB)": v["max_rss_mib"],
     "delta vs baseline (MiB)": v.get("delta_vs_baseline_mib", 0.0),
     "source": v["source"]}
    for k, v in rss.items()
]).set_index("configuration")
display(rss_df.round(1))
print(f"Claim: ~100 MiB RAM. Measured TinyASR delta: +{rss['asr']['delta_vs_baseline_mib']:.1f} MiB (ASR+VAD), "
      f"+{rss['full']['delta_vs_baseline_mib']:.1f} MiB (full stack).")
''')

# --------------------------------------------------------------------------------------------
# 5. Tables
# --------------------------------------------------------------------------------------------
md(r'''
## 4. Speed & accuracy tables

All runs use the same 8 LibriSpeech clips (86.35 s of audio total): 1 warm-up pass, then 5 timed passes (3 for the noise runs). WER/CER use jiwer after lowercasing and removing punctuation. **No other text normalization**, so `Mr.` vs the reference `MISTER` counts as an error (see 4b).

### 4a. Thread scaling (file mode, beam=4)
''')

code(r'''
ts = R["thread_scaling"]
audio_s = R["audio"]["total_s"]
threads_df = pd.DataFrame([
    {"threads": int(n),
     "wall_s mean": v["wall_s"]["mean"], "wall_s std": v["wall_s"]["std"],
     "RTF (x realtime)": v["rtf"], "speedup vs 1T": v["speedup_vs_1"],
     "parallel efficiency %": 100 * v["speedup_vs_1"] / int(n),
     "bit-identical to 1T": v["identical_to_1_thread"]}
    for n, v in ts.items()
]).set_index("threads")
print(f"{R['audio']['clips']} clips, {audio_s:.2f} s audio")
display(threads_df.round(3))
''')

md(r'''
### 4b. Decoding modes at 4 threads

- `file_beam4`: full-context file mode, beam search width 4 (the default)
- `file_beam1_greedy`: same, greedy decoding
- `stream_beam4_200ms`: live session API, fed **200 ms chunks** (3200 samples) as a microphone would, with full-context beam=4 re-passes
''')

code(r'''
import re

import jiwer

modes = R["modes"]
modes_df = pd.DataFrame([
    {"mode": k, "wall_s mean": v["wall_s"]["mean"], "wall_s std": v["wall_s"]["std"],
     "RTF (x realtime)": v["rtf"], "ms / clip": v["ms_per_clip"],
     "WER %": 100 * v["wer"], "CER %": 100 * v["cer"]}
    for k, v in modes.items()
]).set_index("mode")
display(modes_df.round(2))

slow = modes["stream_beam4_200ms"]["wall_s"]["mean"] / modes["file_beam4"]["wall_s"]["mean"]
print(f"Streaming (200 ms chunks) is {slow:.1f}x slower than file mode at the same beam, "
      f"but still {modes['stream_beam4_200ms']['rtf']:.1f}x realtime.")

# How much of the WER is just "Mr." vs "MISTER"?
norm = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(),
                      jiwer.RemoveMultipleSpaces(), jiwer.Strip()])
tr = modes["file_beam4"]["transcripts"]
refs = [norm(t["reference"]) for t in tr]
hyps = [re.sub(r"\bmr\b", "mister", norm(t["hypothesis"])) for t in tr]
print(f"file_beam4 WER with 'mr' -> 'mister' normalization: {100 * jiwer.wer(refs, hyps):.1f}% "
      f"(vs {100 * modes['file_beam4']['wer']:.1f}% raw)")
''')

md(r'''
### 4c. Noise robustness (file mode, beam=4, 4 threads)

Additive white Gaussian noise scaled to each clip's own signal power (seed 42), then clipped to [-1, 1].
''')

code(r'''
noise_rows = [{"condition": "Clean", "RTF (x realtime)": modes["file_beam4"]["rtf"],
               "WER %": 100 * modes["file_beam4"]["wer"], "CER %": 100 * modes["file_beam4"]["cer"]}]
for k, v in R["noise"].items():
    noise_rows.append({"condition": f"{v['snr_db']} dB SNR", "RTF (x realtime)": v["xrt"],
                       "WER %": 100 * v["wer"], "CER %": 100 * v["cer"]})
noise_df = pd.DataFrame(noise_rows).set_index("condition")
display(noise_df.round(2))
''')

md(r'''
### 4d. Spoken language ID (`tinylid`)

Candidates `en,ru,uk` (the languages of the loaded pack), whole clip passed in, 3 repeats per clip. `p` is the reported probability of the chosen language.
''')

code(r'''
lid = R["lid"]
lid_df = pd.DataFrame([
    {"clip": Path(c["file"]).name, "audio_s": manifest[c["file"]]["duration_s"],
     "detected": c["lang"], "correct": c["correct"], "confidence p": c["p"], "latency (ms)": c["latency_ms"]}
    for c in lid["per_clip"]
]).set_index("clip")
display(lid_df.round(3))
print(f"Accuracy {lid['accuracy']:.0%} ({sum(lid_df['correct'])}/{len(lid_df)}) | mean p {lid['mean_p']:.3f} | "
      f"mean latency {lid['mean_latency_ms']:.1f} ms/clip "
      f"(~{1e3 * lid_df['latency (ms)'].sum() / lid_df['audio_s'].sum() / 1e3:.1f} ms per second of audio)")
''')

# --------------------------------------------------------------------------------------------
# 6. Chart
# --------------------------------------------------------------------------------------------
md(r'''
## 5. The chart

Left: speed. Right: accuracy under noise. The chart is saved as `benchmark_chart.png` next to this notebook.
''')

code(r'''
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10.5, "axes.titlesize": 12.5, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1]})

# Left: realtime factor
names = [f"{n} thread{'s' if int(n) > 1 else ''}" for n in ts] + ["Greedy\n4 threads", "Stream 200 ms\n4 threads"]
vals = [v["rtf"] for v in ts.values()] + [modes["file_beam1_greedy"]["rtf"], modes["stream_beam4_200ms"]["rtf"]]
errs = [v["rtf_std"] for v in ts.values()] + [modes["file_beam1_greedy"]["rtf_std"],
                                               modes["stream_beam4_200ms"]["rtf_std"]]
colors = [BLUE] * len(ts) + [ORANGE, AQUA]
x = np.arange(len(vals))
bars = ax1.bar(x, vals, width=0.66, color=colors, edgecolor=SURFACE, linewidth=2, zorder=3,
               yerr=errs, error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3, "zorder": 4})
for b, v in zip(bars, vals):
    ax1.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f}x", ha="center", va="bottom", fontsize=9.5, color=INK)
ax1.axhline(120, ls="--", lw=1.3, color=INK2, zorder=2)
ax1.text(x[-1] + 0.33, 122, "Apple M5 Pro 4T claim: 120x", ha="right", va="bottom", fontsize=9.5, color=INK2)
ax1.set_xticks(x, names, fontsize=9.5)
ax1.set_ylim(0, 165)
ax1.set_ylabel("x realtime (audio s / wall s), higher is faster")
ax1.set_title("CPU speed: realtime factor")
ax1.grid(axis="y", color=GRID, lw=0.8, zorder=0)
ax1.legend(handles=[Patch(color=BLUE, label="File mode, beam=4"),
                    Patch(color=ORANGE, label="File mode, greedy (beam=1)"),
                    Patch(color=AQUA, label="Streaming, 200 ms chunks, beam=4")],
           loc="upper left", frameon=False, fontsize=9)

# Right: WER / CER under noise
conds = list(noise_df.index)
xi = np.arange(len(conds))
w = 0.36
for off, col, color in [(-w / 2, "WER %", BLUE), (w / 2, "CER %", ORANGE)]:
    bb = ax2.bar(xi + off, noise_df[col], width=w, color=color, edgecolor=SURFACE, linewidth=2,
                 zorder=3, label=col.replace(" %", " (%)"))
    for b, v in zip(bb, noise_df[col]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5)
ax2.set_xticks(xi, [c.replace(" SNR", "\nSNR") for c in conds])
ax2.set_ylim(0, max(noise_df["WER %"]) * 1.25)
ax2.set_ylabel("error rate (%), lower is better")
ax2.set_title("Accuracy under Gaussian noise (beam=4)")
ax2.grid(axis="y", color=GRID, lw=0.8, zorder=0)
ax2.legend(loc="upper left", frameon=False, fontsize=9)

fig.suptitle("TinyASR (en-ru-uk INT4) on an 8-core Intel Xeon CPU, no GPU", fontsize=14, fontweight="bold", x=0.01,
             ha="left")
fig.text(0.01, -0.01, f"8 LibriSpeech clips ({audio_s:.2f} s) · mean of 5 runs, error bars = 1 std · "
         "Chakkde AI News · chakkde.com", fontsize=8.5, color=INK2, ha="left")
fig.tight_layout()
fig.savefig(HERE / "benchmark_chart.png", dpi=200, bbox_inches="tight")
plt.show()
print("saved benchmark_chart.png")
''')

# --------------------------------------------------------------------------------------------
# 7. Live demo
# --------------------------------------------------------------------------------------------
md(r'''
## 6. Live inference demo: try your own audio

This cell runs TinyASR live on two clips and prints the reference, the hypothesis, per-clip WER and word timestamps. To test your own recording, add its path to `CLIPS`. It must be a **16 kHz WAV** (mono or stereo). Clips without a manifest reference are transcribed without a WER.
''')

code(r'''
CLIPS = ["audio/librispeech_00.wav", "audio/librispeech_02.wav"]   # <- add your own 16 kHz WAV files here
THREADS, BEAM = 4, 4                                                # beam 1 = greedy (faster)


def transcribe_wav(path, beam=BEAM, threads=THREADS):
    pcm = read_wav(path)
    lib.tinyasr_set_threads(m, threads)
    t0 = time.perf_counter()
    words = transcribe_file(lib, m, pcm, beam)
    return words, pcm.size / SR, time.perf_counter() - t0


if not LIVE:
    print("Skipped: libtinyasr.so or models not found (see Setup).")
else:
    for clip in CLIPS:
        words, dur, wall = transcribe_wav(HERE / clip)
        hyp = words_to_text(words)
        print("=" * 100)
        print(f"{clip}  |  {dur:.2f} s audio  |  {wall * 1e3:.0f} ms  |  {dur / wall:.1f}x realtime  "
              f"|  {THREADS} threads, beam={BEAM}")
        ref = manifest.get(clip, {}).get("reference")
        if ref:
            print(f"REF : {ref}")
        print(f"HYP : {hyp}")
        if ref:
            print(f"WER : {100 * jiwer.wer(norm(ref), norm(hyp)):.1f}%   CER : {100 * jiwer.cer(norm(ref), norm(hyp)):.1f}%")
        print("Word timestamps (s):")
        stamps = [f"[{w['start']:6.2f}-{w['end']:6.2f}] {w['text'].strip()}" for w in words if w.get("text", "").strip()]
        for i in range(0, len(stamps), 4):
            print("   " + "   ".join(f"{s:<26}" for s in stamps[i:i + 4]))
''')

# --------------------------------------------------------------------------------------------
# 8. Takeaways
# --------------------------------------------------------------------------------------------
md(rf'''
## 7. Takeaways & the catch

### What TinyASR gets right
- **It really is tiny.** The en-ru-uk pack is a 31.9 MiB download (36.5 MiB unzipped). VAD, tinypar and tinylid add about 6.2 MiB more.
- **Fast cold start.** ASR+VAD loads in about **191 ms**, tinypar in 3 ms, and tinylid in 26 ms.
- **The RAM claim holds.** ASR+VAD adds **+94.5 MiB** to peak RSS (127.5 MiB total), and the full stack with tinypar and tinylid adds **+108.0 MiB** (140.9 MiB total).
- **Deterministic.** Transcripts are **bit-identical** at 1, 2, 4 and 8 threads.
- **Fast enough for batch work on a laptop-class CPU.** Beam=4 runs at **57x realtime** at 4 threads. Greedy runs at **75.6x** and costs +2 points of WER (11.0% vs 9.0%).
- **LID works out of the box.** tinylid picked English on **8/8 clips** (mean p 0.78), at about 128 ms per clip on average.
- Output is ready to use: punctuation, casing and word timestamps come free.

### The 4 catches we measured
1. **No pip wheel, and the build needs a newer toolchain.** You have to compile `libtinyasr.so` yourself. The build **fails on the system rustc 1.85.1**, so you need rustup and Rust >= 1.86, then write your own `ctypes` bindings, as this notebook does.
2. **About half the headline speed, and scaling stops at 4 threads.** We got **~57x** realtime at 4 threads, against the **120x** claimed on an Apple M5 Pro. Going from 4 to 8 threads adds only about 13% (64.6x, a 2.37x total speedup over 1 thread), so extra cores buy little.
3. **Streaming is 13.8x slower than file mode.** Feeding 200 ms chunks through the session API drops throughput from 58.8x to **4.3x realtime** at the same WER. That is still fine for one live microphone, but it is a much smaller budget if you plan to serve many streams from one box.
4. **Accuracy is good, not magic.** Clean WER is **9.0%** (CER 3.5%). Of the 18 word errors, 6 are just `Mr.` vs `MISTER`, which is a text-normalization issue (6.0% WER once you map it). The other errors are mostly rare proper nouns and split words (*Linnell → Lynell*, *Birket → Birkett*, *Ithaca → Ithica*, *at em → atom*). Under noise, WER rises to 9.5% / 14.0% / **17.5%** at 20 / 10 / 5 dB SNR.

**Bottom line:** TinyASR is a credible choice for offline, CPU-only, low-RAM English transcription in batch or file mode. Before you rely on it, benchmark it on *your* hardware and in streaming mode, and normalize honorifics and numbers before you compare WER.

---

**Chakkde AI News** · Paper / Release to Runnable on CPU, Notebook #1 · [chakkde.com](https://chakkde.com)

Get the next notebook in your inbox: **[Subscribe to Chakkde AI News]({SUBSCRIBE_URL})**
''')


def main():
    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        "title": "TinyASR on a Plain 8-Core CPU: Reproducible Benchmark & The Catch",
        "authors": [{"name": "Chakkde AI News"}],
    })
    nbformat.validate(nb)
    nbformat.write(nb, str(OUT_PATH))
    print(f"wrote {OUT_PATH} ({len(cells)} cells)")


if __name__ == "__main__":
    main()

