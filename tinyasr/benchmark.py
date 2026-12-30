#!/usr/bin/env python3
"""CPU benchmark of TelegramMessenger/TinyASR (libtinyasr.so) through ctypes.

Measures system info, model load time, isolated peak RSS, thread scaling, decoding modes
(file beam=4 / file greedy / streaming session) with WER/CER, noise robustness and spoken
language ID. Prints a summary and writes everything to results.json next to this script.

Usage:
    python3 benchmark.py                       # full benchmark
    python3 benchmark.py --worker-rss MODE     # internal: MODE in {baseline, asr, full}
"""

import argparse
import ctypes
import gzip
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIB_PATH = HERE / "tinyasr_src/target/release/libtinyasr.so"
ASR_PATH = HERE / "models/en-ru-uk.tzf"
VAD_PATH = HERE / "models/silero_vad.onnx"
PARA_PATH = HERE / "models/tinypar.tpar"
LID_PATH = HERE / "models/tinylid.bin"
MANIFEST_PATH = HERE / "audio/manifest.json"
RESULTS_PATH = HERE / "results.json"

SR = 16000
LANG = b"en"
LID_CANDIDATES = b"en,ru,uk"
EXPECTED_LANG = "en"
THREADS_SWEEP = [1, 2, 4, 8]
MODE_THREADS = 4
RUNS = 5
WARMUP = 1
LOAD_REPEATS = 5
NOISE_SNRS_DB = [20, 10, 5]
NOISE_SEED = 42
NOISE_RUNS = 3
STREAM_CHUNK = 3200  # 200 ms at 16 kHz
LID_REPEATS = 3
ERR_LEN = 1024


def display_path(p):
    """Path relative to this folder for results/logs, or just the file name if it lives elsewhere."""
    p = Path(p).resolve()
    try:
        return p.relative_to(HERE).as_posix()
    except ValueError:
        return p.name


# --------------------------------------------------------------------------------------------
# ctypes bindings
# --------------------------------------------------------------------------------------------

def load_lib(path=LIB_PATH):
    lib = ctypes.CDLL(str(path))
    vp, cp, sz, u32 = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32
    fptr = ctypes.POINTER(ctypes.c_float)

    def sig(name, restype, *argtypes):
        fn = getattr(lib, name)
        fn.restype = restype
        fn.argtypes = list(argtypes)

    sig("tinyasr_version", u32)
    sig("tinyasr_load_file", vp, cp, cp, cp, sz)
    sig("tinyasr_set_para_file", ctypes.c_int, vp, cp, cp, sz)
    sig("tinyasr_free", None, vp)
    sig("tinyasr_lang_count", u32, vp)
    sig("tinyasr_lang", cp, vp, u32)
    sig("tinyasr_set_threads", None, vp, u32)
    sig("tinyasr_file_new", vp, vp, cp, u32, cp, sz)
    sig("tinyasr_file_push", None, vp, fptr, sz)
    sig("tinyasr_file_finish", None, vp)
    sig("tinyasr_file_next", cp, vp)
    sig("tinyasr_file_free", None, vp)
    sig("tinyasr_session_new", vp, vp, cp, vp, u32, ctypes.c_int, cp, sz)
    sig("tinyasr_session_push", cp, vp, fptr, sz)
    sig("tinyasr_session_finish", cp, vp)
    sig("tinyasr_session_free", None, vp)
    sig("tinylid_load", vp, cp, sz)  # const uint8_t *: bytes passed as char *
    sig("tinylid_free", None, vp)
    sig("tinylid_set_vad", ctypes.c_int32, vp, cp, sz)
    sig("tinylid_detect", ctypes.c_int32, vp, fptr, sz, cp, cp, sz, ctypes.POINTER(ctypes.c_float))
    return lib


def _pcm_ptr(pcm):
    return pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def load_models(lib, para=False):
    err = ctypes.create_string_buffer(ERR_LEN)
    m = lib.tinyasr_load_file(str(ASR_PATH).encode(), str(VAD_PATH).encode(), err, ERR_LEN)
    if not m:
        raise RuntimeError(f"tinyasr_load_file failed: {err.value.decode(errors='replace')}")
    if para:
        set_para(lib, m)
    return m


def set_para(lib, m):
    err = ctypes.create_string_buffer(ERR_LEN)
    if lib.tinyasr_set_para_file(m, str(PARA_PATH).encode(), err, ERR_LEN) != 1:
        raise RuntimeError(f"tinyasr_set_para_file failed: {err.value.decode(errors='replace')}")


def load_lid(lib):
    data = LID_PATH.read_bytes()
    lid = lib.tinylid_load(data, len(data))
    if not lid:
        raise RuntimeError("tinylid_load failed")
    vad = VAD_PATH.read_bytes()
    if lib.tinylid_set_vad(lid, vad, len(vad)) != 0:
        raise RuntimeError("tinylid_set_vad failed")
    return lid


def model_langs(lib, m):
    return [lib.tinyasr_lang(m, i).decode() for i in range(lib.tinyasr_lang_count(m))]


def words_to_text(words):
    parts = []
    for w in words:
        t = w.get("text", "")
        if w.get("join") and parts:
            parts[-1] += t
        else:
            parts.append(t)
    return " ".join(" ".join(parts).split())


def transcribe_file(lib, m, pcm, beam=0):
    """Full-context file mode: push the whole clip, finish, drain all pieces."""
    err = ctypes.create_string_buffer(ERR_LEN)
    f = lib.tinyasr_file_new(m, LANG, beam, err, ERR_LEN)
    if not f:
        raise RuntimeError(f"tinyasr_file_new failed: {err.value.decode(errors='replace')}")
    pieces = []
    try:
        lib.tinyasr_file_push(f, _pcm_ptr(pcm), pcm.size)
        while (s := lib.tinyasr_file_next(f)):
            pieces.extend(json.loads(s))
        lib.tinyasr_file_finish(f)
        while (s := lib.tinyasr_file_next(f)):
            pieces.extend(json.loads(s))
    finally:
        lib.tinyasr_file_free(f)
    return words_to_text(pieces)


def _apply_events(raw, words):
    if not raw:
        return
    for ev in json.loads(raw):
        if ev.get("type") == "commit":
            words.extend(ev.get("words", []))
        elif ev.get("type") == "replace":
            words[:] = ev.get("words", [])


def transcribe_stream(lib, m, pcm, beam=4, low_cpu=0, chunk=STREAM_CHUNK):
    """Live session mode: push fixed-size chunks, then finish; keep committed words."""
    err = ctypes.create_string_buffer(ERR_LEN)
    s = lib.tinyasr_session_new(m, LANG, None, beam, low_cpu, err, ERR_LEN)
    if not s:
        raise RuntimeError(f"tinyasr_session_new failed: {err.value.decode(errors='replace')}")
    words = []
    try:
        for i in range(0, pcm.size, chunk):
            part = pcm[i:i + chunk]
            _apply_events(lib.tinyasr_session_push(s, _pcm_ptr(part), part.size), words)
        _apply_events(lib.tinyasr_session_finish(s), words)
    finally:
        lib.tinyasr_session_free(s)
    return words_to_text(words)


def lid_detect(lib, lid, pcm):
    out = ctypes.create_string_buffer(32)
    p = ctypes.c_float(0.0)
    rc = lib.tinylid_detect(lid, _pcm_ptr(pcm), pcm.size, LID_CANDIDATES, out, 32, ctypes.byref(p))
    return rc, out.value.decode(), float(p.value)


# --------------------------------------------------------------------------------------------
# Data, metrics, helpers
# --------------------------------------------------------------------------------------------

def load_clips():
    import soundfile as sf

    clips = []
    for item in json.loads(MANIFEST_PATH.read_text()):
        pcm, sr = sf.read(str(HERE / item["file"]), dtype="float32", always_2d=True)
        if sr != SR:
            raise ValueError(f"{item['file']}: expected {SR} Hz, got {sr}")
        pcm = np.ascontiguousarray(pcm.mean(axis=1), dtype=np.float32)
        clips.append({**item, "pcm": pcm, "audio_s": pcm.size / SR})
    return clips


_NORMALIZER = None


def normalize(text):
    global _NORMALIZER
    if _NORMALIZER is None:
        import jiwer

        _NORMALIZER = jiwer.Compose([
            jiwer.ToLowerCase(),
            jiwer.RemovePunctuation(),
            jiwer.RemoveMultipleSpaces(),
            jiwer.Strip(),
        ])
    return _NORMALIZER(text)


def error_rates(refs, hyps):
    import jiwer

    r = [normalize(x) for x in refs]
    h = [normalize(x) for x in hyps]
    return {"wer": float(jiwer.wer(r, h)), "cer": float(jiwer.cer(r, h))}


def stats(xs):
    return {
        "mean": float(statistics.mean(xs)),
        "std": float(statistics.stdev(xs)) if len(xs) > 1 else 0.0,
        "min": float(min(xs)),
        "max": float(max(xs)),
        "runs": [float(x) for x in xs],
    }


def timed_passes(fn, clips, warmup=WARMUP, runs=RUNS):
    """Run fn(pcm) over all clips: `warmup` untimed passes, then `runs` timed passes."""
    for _ in range(warmup):
        for c in clips:
            fn(c["pcm"])
    walls, texts = [], None
    for _ in range(runs):
        t0 = time.perf_counter()
        out = [fn(c["pcm"]) for c in clips]
        walls.append(time.perf_counter() - t0)
        texts = out
    return walls, texts


def speed_summary(walls, audio_s, n_clips):
    st = stats(walls)
    return {
        "wall_s": st,
        "rtf": audio_s / st["mean"],  # audio seconds per wall second ("x realtime")
        "rtf_std": float(np.std([audio_s / w for w in walls], ddof=1)) if len(walls) > 1 else 0.0,
        "clips_per_s": n_clips / st["mean"],
        "ms_per_clip": 1000.0 * st["mean"] / n_clips,
    }


def add_noise(pcm, snr_db, rng):
    p_sig = float(np.mean(pcm.astype(np.float64) ** 2))
    p_noise = p_sig / (10.0 ** (snr_db / 10.0))
    noisy = pcm + rng.standard_normal(pcm.size) * np.sqrt(p_noise)
    return np.ascontiguousarray(np.clip(noisy, -1.0, 1.0), dtype=np.float32)


# --------------------------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------------------------

def system_info(lib):
    cpu = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, val = line.partition(":")
            if key.strip() in ("model name", "Hardware", "Processor") and val.strip():
                cpu = val.strip()
                break
    except OSError:
        pass
    ram_gb = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_gb = int(line.split()[1]) / 1024 ** 2
                break
    except OSError:
        pass

    def ver(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    models = {}
    for p in (ASR_PATH, VAD_PATH, PARA_PATH, LID_PATH):
        gz = p.with_name(p.name + ".gz")
        gz_bytes = gz.stat().st_size if gz.exists() else None
        if gz_bytes is not None and not p.exists():
            with gzip.open(gz, "rb") as fh:
                raw_bytes = sum(len(b) for b in iter(lambda: fh.read(1 << 20), b""))
        else:
            raw_bytes = p.stat().st_size if p.exists() else None
        models[p.name] = {"uncompressed_bytes": raw_bytes, "gz_bytes": gz_bytes}

    return {
        "cpu_model": cpu,
        "logical_cores": os.cpu_count(),
        "ram_total_gb": round(ram_gb, 2) if ram_gb else None,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "jiwer": ver("jiwer"),
        "soundfile": ver("soundfile"),
        "tinyasr_version": int(lib.tinyasr_version()),
        "library": display_path(LIB_PATH),
        "model_files": models,
    }


def bench_load(lib):
    asr_times, para_times, langs = [], [], None
    for _ in range(LOAD_REPEATS):
        t0 = time.perf_counter()
        m = load_models(lib)
        asr_times.append(time.perf_counter() - t0)
        langs = model_langs(lib, m)
        t0 = time.perf_counter()
        set_para(lib, m)
        para_times.append(time.perf_counter() - t0)
        lib.tinyasr_free(m)
    lid_times = []
    for _ in range(LOAD_REPEATS):
        t0 = time.perf_counter()
        lid = load_lid(lib)
        lid_times.append(time.perf_counter() - t0)
        lib.tinylid_free(lid)
    return {
        "asr_vad_load_s": stats(asr_times),
        "para_load_s": stats(para_times),
        "lid_vad_load_s": stats(lid_times),
        "model_languages": langs,
    }


def worker_rss(mode):
    """Runs in an isolated subprocess under /usr/bin/time -v; prints one JSON line."""
    import resource

    out = {"mode": mode}
    if mode != "baseline":
        lib = load_lib()
        clip = max(load_clips(), key=lambda c: c["audio_s"])
        m = load_models(lib, para=(mode == "full"))
        lib.tinyasr_set_threads(m, MODE_THREADS)
        if mode == "full":
            lid = load_lid(lib)
            out["lid"] = lid_detect(lib, lid, clip["pcm"])[1]
        t0 = time.perf_counter()
        out["text"] = transcribe_file(lib, m, clip["pcm"])
        out["wall_s"] = time.perf_counter() - t0
        out["clip"] = clip["file"]
        out["audio_s"] = clip["audio_s"]
        if mode == "full":
            lib.tinylid_free(lid)
        lib.tinyasr_free(m)
    out["self_maxrss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(out))


def bench_rss():
    labels = {
        "baseline": "python + numpy only",
        "asr": f"ASR+VAD loaded, longest clip transcribed @ {MODE_THREADS} threads",
        "full": f"ASR+VAD+para+LID loaded, longest clip transcribed @ {MODE_THREADS} threads",
    }
    have_time = Path("/usr/bin/time").exists()
    res = {}
    for mode, label in labels.items():
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-rss", mode]
        if have_time:
            cmd = ["/usr/bin/time", "-v"] + cmd
        p = subprocess.run(cmd, capture_output=True, text=True)
        entry = {"description": label, "returncode": p.returncode}
        m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", p.stderr)
        entry["max_rss_mib"] = int(m.group(1)) / 1024 if m else None
        lines = [ln for ln in p.stdout.strip().splitlines() if ln.startswith("{")]
        if lines:
            info = json.loads(lines[-1])
            entry["self_maxrss_mib"] = info.pop("self_maxrss_mib", None)
            entry["worker"] = info
            if entry["max_rss_mib"] is None:
                entry["max_rss_mib"] = entry["self_maxrss_mib"]
        if p.returncode != 0:
            entry["stderr_tail"] = p.stderr[-2000:]
        entry["source"] = "/usr/bin/time -v" if (have_time and m) else "getrusage(RUSAGE_SELF)"
        res[mode] = entry
    base = res["baseline"].get("max_rss_mib")
    for mode in ("asr", "full"):
        if base is not None and res[mode].get("max_rss_mib") is not None:
            res[mode]["delta_vs_baseline_mib"] = res[mode]["max_rss_mib"] - base
    return res


def bench_threads(lib, m, clips, audio_s):
    res, ref_texts = {}, None
    for n in THREADS_SWEEP:
        lib.tinyasr_set_threads(m, n)
        walls, texts = timed_passes(lambda pcm: transcribe_file(lib, m, pcm, 0), clips)
        if ref_texts is None:
            ref_texts = texts
        res[str(n)] = {**speed_summary(walls, audio_s, len(clips)),
                       "identical_to_1_thread": texts == ref_texts}
        print(f"  threads={n}: {res[str(n)]['wall_s']['mean']:.3f}s  RTF {res[str(n)]['rtf']:.1f}x",
              flush=True)
    base = res[str(THREADS_SWEEP[0])]["wall_s"]["mean"]
    for v in res.values():
        v["speedup_vs_1"] = base / v["wall_s"]["mean"]
    return res


def bench_modes(lib, m, clips, audio_s):
    lib.tinyasr_set_threads(m, MODE_THREADS)
    refs = [c["reference"] for c in clips]
    modes = {
        "file_beam4": lambda pcm: transcribe_file(lib, m, pcm, 4),
        "file_beam1_greedy": lambda pcm: transcribe_file(lib, m, pcm, 1),
        "stream_beam4_200ms": lambda pcm: transcribe_stream(lib, m, pcm, 4, 0, STREAM_CHUNK),
    }
    res = {}
    for name, fn in modes.items():
        walls, texts = timed_passes(fn, clips)
        res[name] = {
            **speed_summary(walls, audio_s, len(clips)),
            **error_rates(refs, texts),
            "transcripts": [{"file": c["file"], "reference": c["reference"], "hypothesis": t,
                             "hypothesis_normalized": normalize(t)} for c, t in zip(clips, texts)],
        }
        print(f"  {name}: RTF {res[name]['rtf']:.1f}x  WER {res[name]['wer']:.2%}  "
              f"CER {res[name]['cer']:.2%}", flush=True)
    return res


def bench_noise(lib, m, clips, audio_s):
    lib.tinyasr_set_threads(m, MODE_THREADS)
    refs = [c["reference"] for c in clips]
    res = {}
    for snr in NOISE_SNRS_DB:
        rng = np.random.default_rng(NOISE_SEED)
        noisy = [{"pcm": add_noise(c["pcm"], snr, rng)} for c in clips]
        walls, texts = timed_passes(lambda pcm: transcribe_file(lib, m, pcm, 4), noisy,
                                    warmup=0, runs=NOISE_RUNS)
        sp = speed_summary(walls, audio_s, len(clips))
        res[f"{snr}dB"] = {
            "snr_db": snr,
            **error_rates(refs, texts),
            "xrt": sp["rtf"],  # audio seconds per wall second
            "wall_s": sp["wall_s"],
            "transcripts": texts,
        }
        print(f"  SNR {snr:>2} dB: WER {res[f'{snr}dB']['wer']:.2%}  CER {res[f'{snr}dB']['cer']:.2%}  "
              f"xRT {sp['rtf']:.1f}x", flush=True)
    return res


def bench_lid(lib, clips):
    lid = load_lid(lib)
    try:
        lid_detect(lib, lid, clips[0]["pcm"])  # warmup
        per_clip = []
        for c in clips:
            lat = []
            for _ in range(LID_REPEATS):
                t0 = time.perf_counter()
                rc, lang, p = lid_detect(lib, lid, c["pcm"])
                lat.append(1000.0 * (time.perf_counter() - t0))
            per_clip.append({"file": c["file"], "rc": rc, "lang": lang, "p": p,
                             "latency_ms": float(statistics.mean(lat)),
                             "correct": rc == 1 and lang == EXPECTED_LANG})
    finally:
        lib.tinylid_free(lid)
    return {
        "candidates": LID_CANDIDATES.decode(),
        "expected": EXPECTED_LANG,
        "accuracy": sum(x["correct"] for x in per_clip) / len(per_clip),
        "mean_p": float(statistics.mean(x["p"] for x in per_clip)),
        "mean_latency_ms": float(statistics.mean(x["latency_ms"] for x in per_clip)),
        "repeats_per_clip": LID_REPEATS,
        "per_clip": per_clip,
    }


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------

def print_summary(r):
    s = r["system"]
    print("\n" + "=" * 72)
    print(f"TinyASR v{s['tinyasr_version']} | {s['cpu_model']} | {s['logical_cores']} cores | "
          f"{s['ram_total_gb']} GB RAM | Python {s['python']}")
    print(f"Audio: {r['audio']['clips']} clips, {r['audio']['total_s']:.2f} s")
    ld = r["load"]
    print(f"Load ASR+VAD: {ld['asr_vad_load_s']['mean'] * 1000:.1f} ± {ld['asr_vad_load_s']['std'] * 1000:.1f} ms"
          f" | para: {ld['para_load_s']['mean'] * 1000:.1f} ms | LID: {ld['lid_vad_load_s']['mean'] * 1000:.1f} ms")

    print("\nPeak RSS (isolated subprocess)")
    for k, v in r["peak_rss"].items():
        rss = v.get("max_rss_mib")
        print(f"  {k:<9} {rss if rss is None else f'{rss:8.1f} MiB'}  {v['description']}")

    print("\nThread scaling (file mode, beam=4)")
    print(f"  {'thr':>3} {'wall s':>14} {'RTF':>8} {'clips/s':>8} {'speedup':>8}")
    for n, v in r["thread_scaling"].items():
        print(f"  {n:>3} {v['wall_s']['mean']:7.3f}±{v['wall_s']['std']:.3f} {v['rtf']:7.1f}x "
              f"{v['clips_per_s']:8.2f} {v['speedup_vs_1']:7.2f}x")

    print(f"\nModes @ {MODE_THREADS} threads")
    print(f"  {'mode':<20} {'wall s':>14} {'RTF':>8} {'WER':>7} {'CER':>7}")
    for k, v in r["modes"].items():
        print(f"  {k:<20} {v['wall_s']['mean']:7.3f}±{v['wall_s']['std']:.3f} {v['rtf']:7.1f}x "
              f"{v['wer']:7.2%} {v['cer']:7.2%}")

    print(f"\nNoise robustness (file beam=4, seed={NOISE_SEED})")
    clean = r["modes"]["file_beam4"]
    print(f"  {'clean':<8} WER {clean['wer']:7.2%}  CER {clean['cer']:7.2%}  xRT {clean['rtf']:6.1f}x")
    for k, v in r["noise"].items():
        print(f"  {k:<8} WER {v['wer']:7.2%}  CER {v['cer']:7.2%}  xRT {v['xrt']:6.1f}x")

    lid = r["lid"]
    print(f"\nLID ({lid['candidates']}): accuracy {lid['accuracy']:.0%}, mean p {lid['mean_p']:.3f}, "
          f"mean latency {lid['mean_latency_ms']:.1f} ms/clip")
    print("=" * 72)
    print(f"Saved: {display_path(RESULTS_PATH)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker-rss", choices=["baseline", "asr", "full"], help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker_rss:
        worker_rss(args.worker_rss)
        return

    lib = load_lib()
    clips = load_clips()
    audio_s = sum(c["audio_s"] for c in clips)
    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {"lang": LANG.decode(), "threads_sweep": THREADS_SWEEP, "mode_threads": MODE_THREADS,
                   "warmup": WARMUP, "runs": RUNS, "stream_chunk_samples": STREAM_CHUNK,
                   "noise_snrs_db": NOISE_SNRS_DB, "noise_seed": NOISE_SEED, "noise_runs": NOISE_RUNS},
        "audio": {"clips": len(clips), "total_s": audio_s,
                  "files": [{"file": c["file"], "audio_s": c["audio_s"]} for c in clips]},
    }

    print("[1/7] System info", flush=True)
    results["system"] = system_info(lib)
    print("[2/7] Model load time", flush=True)
    results["load"] = bench_load(lib)
    print("[3/7] Peak RSS (subprocesses)", flush=True)
    results["peak_rss"] = bench_rss()

    m = load_models(lib)
    try:
        print("[4/7] Thread scaling", flush=True)
        results["thread_scaling"] = bench_threads(lib, m, clips, audio_s)
        print("[5/7] Mode comparison", flush=True)
        results["modes"] = bench_modes(lib, m, clips, audio_s)
        print("[6/7] Noise robustness", flush=True)
        results["noise"] = bench_noise(lib, m, clips, audio_s)
    finally:
        lib.tinyasr_free(m)
    print("[7/7] Language ID", flush=True)
    results["lid"] = bench_lid(lib, clips)

    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print_summary(results)


if __name__ == "__main__":
    main()

