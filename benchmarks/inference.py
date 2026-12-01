"""Benchmark the bundled API model in a fresh process, including waveform decoding.

Run once per checkout. Pass the same reference path to both runs; the first run
creates it from the seeded test sentence. Times exclude HTTP and file encoding.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True, help="Result JSON")
    parser.add_argument("--reference", type=Path, required=True,
                        help="Shared reference WAV. The first run creates it if missing.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--long", action="store_true", help="Also cross position 256 mid-request")
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("tts_api_bench", root / "api-qwen.py")
    api = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = api
    spec.loader.exec_module(api)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    log = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
           "precision": "bfloat16", "attention": "sdpa", "requests": [], "switches": []}
    text = "你好，今天的天气很好，我们去公园散步吧。"
    custom = dict(text=text, speaker="himari", language="Chinese")
    log.update(model="Qwen3-TTS-12Hz-1.7B-Base", lora="afterglow_qwen3tts",
               custom_input=custom, repeats=args.repeats, chunk_size=12, cuda=torch.version.cuda)

    def memory():
        return {"allocated_mib": torch.cuda.memory_allocated() / 2**20,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}

    def run(label, method, kwargs, seed, stream=False):
        torch.manual_seed(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        first_ms = None
        if stream:
            chunks = []
            for audio, sr, _ in method(**kwargs):
                if first_ms is None:
                    first_ms = (perf_counter() - start) * 1000
                chunks.append(audio)
            audio = np.concatenate(chunks)
        else:
            waves, sr = method(**kwargs)
            audio = waves[0]
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        if sr != 24000 or audio.size < 2 or not np.isfinite(audio).all() or not np.any(audio):
            raise ValueError(f"Invalid waveform from {label}")
        result = dict(case=label, seed=seed, seconds=elapsed, first_ms=first_ms,
                      audio_seconds=len(audio) / sr, samples=len(audio), sample_rate=sr,
                      rtf=elapsed * sr / len(audio),
                      sha256=hashlib.sha256(audio.tobytes()).hexdigest(), **memory())
        log["requests"].append(result)
        print(json.dumps(result), flush=True)
        return audio, sr

    def switch(label, action, *params):
        torch.cuda.synchronize()
        start = perf_counter()
        action(*params)
        torch.cuda.synchronize()
        log["switches"].append(dict(case=label, ms=(perf_counter() - start) * 1000))

    start = perf_counter()
    api.load_model(str(root / "Qwen3-TTS-12Hz-1.7B-Base"), torch.bfloat16,
                   "sdpa", enable_lora_all=True, lora_name="afterglow_qwen3tts",
                   lora_speaker=custom["speaker"])
    torch.cuda.synchronize()
    log["load"] = dict(seconds=perf_counter() - start, **memory())
    engine = api.tts_model
    log["text_embedding_device"] = str(engine.model.model.talker.get_text_embeddings().weight.device)
    audio, sr = run("first_request", engine.generate_custom_voice, custom, 1200)
    if not args.reference.exists():
        sf.write(args.reference, audio, sr)
    log["reference_sha256"] = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    for i in range(args.repeats):
        seed = 1201 + i
        run("custom", engine.generate_custom_voice, custom, seed)
        run("stream", engine.generate_custom_voice_streaming, dict(custom, chunk_size=12),
            seed, stream=True)
    # Identical work even if different kernels produce a different EOS on sampled text.
    fixed = dict(custom, min_new_tokens=96, max_new_tokens=96)
    for i in range(args.repeats):
        run("fixed_96", engine.generate_custom_voice, fixed, 1500 + i)
    if args.long:
        run("long_280", engine.generate_custom_voice_streaming,
            dict(custom, min_new_tokens=280, max_new_tokens=280, chunk_size=12), 1550, stream=True)
        run("short_after_long", engine.generate_custom_voice, custom, 1201)
    manager = api.lora_manager
    for i in range(args.repeats):
        switch("adapter", manager.activate, "mygo_qwen3tts", "anon")
        switch("speaker", manager.activate, "mygo_qwen3tts", "soyo")
        switch("adapter", manager.activate, "afterglow_qwen3tts", "himari")
    switch("unload", manager.deactivate)
    clone = dict(text="我们出发吧。", language="Chinese", ref_audio=str(args.reference))
    run("icl", engine.generate_voice_clone, dict(clone, ref_text=text), 1600)
    run("xvector_stream", engine.generate_voice_clone_streaming,
        dict(clone, xvec_only=True, chunk_size=12), 1601, stream=True)
    args.output.write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
