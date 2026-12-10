"""Benchmark the bundled API model in a fresh process, including waveform decoding.

Run in one fresh process per checkout. Use --assets-root and --reference to share
the model, LoRA adapters and reference waveform. The first run creates the WAV.
Times exclude HTTP and file encoding. CUDA allocator memory is sampled before
load and after each request after synchronizing. Peak counters reset per request
without clearing reserved memory. The first long request can include graph capture.
"""

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch


def backend_fingerprint():
    import faster_qwen3_tts

    source_root = Path(faster_qwen3_tts.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(source_root.rglob("*.py")):
        relative_path = path.relative_to(source_root).as_posix().encode("utf-8")
        contents = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(relative_path + b"\0" + hashlib.sha256(contents).digest())
    return {"version": version("faster-qwen3-tts"), "source_sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Checkout containing the API and model code")
    parser.add_argument("--assets-root", type=Path,
                        help="Directory containing the model and lora folders (defaults to --root)")
    parser.add_argument("--output", type=Path, required=True, help="Result JSON")
    parser.add_argument("--reference", type=Path, required=True,
                        help="Shared reference WAV. The first run creates it if missing.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--long", action="store_true", help="Also cross position 256 mid-request")
    parser.add_argument("--long-repeats", type=int, default=1,
                        help="Number of long requests when --long is enabled")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.long_repeats < 1:
        parser.error("--long-repeats must be at least 1")
    root = args.root.resolve()
    assets_root = args.assets_root.resolve() if args.assets_root else root
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("tts_api_bench", root / "api-qwen.py")
    api = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = api
    spec.loader.exec_module(api)
    api._LORA_ROOT = str(assets_root / "lora")
    log = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
           "python": platform.python_version(), "transformers": version("transformers"),
           "faster_qwen3_tts": backend_fingerprint(),
           "precision": "bfloat16", "attention": "sdpa", "requests": [], "switches": []}
    text = "你好，今天的天气很好，我们去公园散步吧。"
    custom = dict(text=text, speaker="himari", language="Chinese")
    model_name = "Qwen3-TTS-12Hz-1.7B-Base"
    lora_name = "afterglow_qwen3tts"
    log.update(model=model_name, lora=lora_name, custom_input=custom, repeats=args.repeats,
               long_repeats=args.long_repeats if args.long else 0, chunk_size=12,
               cuda=torch.version.cuda)

    def memory():
        return {"allocated_mib": torch.cuda.memory_allocated() / 2**20,
                "reserved_mib": torch.cuda.memory_reserved() / 2**20,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}

    def run(label, method, kwargs, seed, stream=False):
        torch.manual_seed(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        first_ms = None
        first_chunk = None
        if stream:
            chunks = []
            for audio, sr, timing in method(**kwargs):
                if first_ms is None:
                    first_ms = (perf_counter() - start) * 1000
                    first_chunk = dict(samples=len(audio), prefill_ms=timing.get("prefill_ms"),
                                       decode_ms=timing.get("decode_ms"))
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
        if first_chunk is not None:
            result["first_chunk"] = first_chunk
        log["requests"].append(result)
        print(json.dumps(result), flush=True)
        return audio, sr

    def switch(label, action, *params):
        torch.cuda.synchronize()
        start = perf_counter()
        action(*params)
        torch.cuda.synchronize()
        log["switches"].append(dict(case=label, ms=(perf_counter() - start) * 1000))

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    log["idle_before_load"] = memory()
    start = perf_counter()
    api.load_model(str(assets_root / model_name), torch.bfloat16, "sdpa", enable_lora_all=True,
                   lora_name=lora_name, lora_speaker=custom["speaker"])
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
        long_stream = dict(custom, min_new_tokens=280, max_new_tokens=280, chunk_size=12)
        for i in range(args.long_repeats):
            run("long_280", engine.generate_custom_voice_streaming, long_stream, 1550 + i,
                stream=True)
        run("short_after_long", engine.generate_custom_voice, custom, 1201)
    manager = api.lora_manager
    for i in range(args.repeats):
        switch("adapter", manager.activate, "mygo_qwen3tts", "anon")
        switch("speaker", manager.activate, "mygo_qwen3tts", "soyo")
        switch("adapter", manager.activate, lora_name, custom["speaker"])
    switch("unload", manager.deactivate)
    clone = dict(text="我们出发吧。", language="Chinese", ref_audio=str(args.reference))
    run("icl", engine.generate_voice_clone, dict(clone, ref_text=text), 1600)
    run("xvector_stream", engine.generate_voice_clone_streaming,
        dict(clone, xvec_only=True, chunk_size=12), 1601, stream=True)
    args.output.write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
