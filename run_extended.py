import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from russian import normalize_russian

from normalize import normalize_text
from normalize_extended import normalize_extended
from run_experiment import (
    CRISPASR, GIGAAM, OMNIVOICE_REPO, OMNIVOICE_REVISION, REFERENCE_TEXT, ROOT, STEPS,
    contains_target, file_sha256, transcribe, write_csv,
)


DATASET = ROOT / "data/extended.csv"
XTTS_DIR = ROOT / ".local/models/xtts-v2"
AUDIO_VARIANTS = ("raw", "external", "context")
TEXT_VARIANTS = ("original_rules", "external", "context")


def match(text, expected):
    return int(any(contains_target(text, form) for form in expected.split("|")))


def prepare(text, variant):
    if variant == "external":
        return normalize_russian(text)
    if variant == "context":
        return normalize_extended(text)
    if variant == "original_rules":
        return normalize_text(text)
    return text


def load_engine(args):
    import torch

    if args.engine == "omni":
        from huggingface_hub import snapshot_download
        from omnivoice import OmniVoice

        weights = snapshot_download(OMNIVOICE_REPO, revision=OMNIVOICE_REVISION)
        dtype = torch.float32 if args.device == "cpu" else torch.float16
        model = OmniVoice.from_pretrained(weights, device_map=args.device, dtype=dtype)
        prompt = model.create_voice_clone_prompt(ref_audio=str(args.reference), ref_text=args.reference_text)

        def synthesize(text):
            return model.generate(text=text, language="Russian", voice_clone_prompt=prompt, num_step=STEPS)[0]

        return synthesize, model.sampling_rate, {"omnivoice": version("omnivoice"), "revision": OMNIVOICE_REVISION}

    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    config = XttsConfig()
    config.load_json(args.xtts_dir / "config.json")
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=args.xtts_dir)
    model.to(args.device)
    latent, embedding = model.get_conditioning_latents(audio_path=[str(args.reference)])

    def synthesize(text):
        return model.inference(text, "ru", latent, embedding)["wav"]

    metadata = {"coqui-tts": version("coqui-tts"), "checkpoint_sha256": file_sha256(args.xtts_dir / "model.pth")}
    return synthesize, config.audio.output_sample_rate, metadata


def evaluate_text(examples):
    rows = []
    for example in examples:
        for variant in TEXT_VARIANTS:
            text = prepare(example["text"], variant)
            rows.append({**example, "variant": variant, "input": text, "observed": text,
                         "match": match(text, example["expected"])})
    return rows


def evaluate_audio(examples, args, synthesize, sample_rate):
    import soundfile as sf
    import torch

    audio_dir = args.output / "audio"
    audio_dir.mkdir()
    pending = []
    rows = []

    def collect(row, future):
        transcript = future.result()
        rows.append({**row, "observed": transcript, "match": match(transcript, row["expected"])})

    with ThreadPoolExecutor(max_workers=args.asr_workers) as pool:
        for index, example in enumerate(examples):
            for variant in AUDIO_VARIANTS:
                text = prepare(example["text"], variant)
                torch.manual_seed(args.seed + index)
                path = audio_dir / f"{example['id']}-{variant}.wav"
                sf.write(path, synthesize(text), sample_rate)
                future = pool.submit(transcribe, path, CRISPASR, GIGAAM, 2)
                pending.append(({**example, "variant": variant, "input": text}, future))
                if len(pending) >= 2 * args.asr_workers:
                    collect(*pending.pop(0))
            print(f"{args.engine}: {index + 1}/{len(examples)}", flush=True)
        for item in pending:
            collect(*item)
    return rows


def summarize(rows):
    variants = tuple(dict.fromkeys(row["variant"] for row in rows))
    categories = ["all", *sorted({row["category"] for row in rows})]
    table = []
    for category in categories:
        subset = [row for row in rows if category == "all" or row["category"] == category]
        for variant in variants:
            results = [row for row in subset if row["variant"] == variant]
            correct = sum(row["match"] for row in results)
            table.append({"category": category, "variant": variant, "correct": correct,
                          "total": len(results), "match_rate": round(correct / len(results), 6)})
    return table


def main():
    parser = argparse.ArgumentParser(description="Сравнение нормализации текста и двух моделей озвучки")
    parser.add_argument("--engine", choices=("text", "omni", "xtts"), required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-text", default=REFERENCE_TEXT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--asr-workers", type=int, default=4)
    parser.add_argument("--xtts-dir", type=Path, default=XTTS_DIR)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1 or args.asr_workers < 1:
        parser.error("Число примеров и процессов должно быть положительным")
    if args.output.exists():
        parser.error(f"Папка уже существует: {args.output}")
    if args.engine != "text":
        if args.reference is None or not args.reference.is_file():
            parser.error("Для озвучки нужен общий WAV-образец в --reference")
        if not CRISPASR.is_file() or not GIGAAM.is_file():
            parser.error("Не найдены CrispASR или GigaAM. См. установку в README.")

    with DATASET.open(newline="", encoding="utf-8") as file:
        examples = [row for row in csv.DictReader(file) if row["split"] == args.split][:args.limit]

    metadata = {"engine": args.engine, "split": args.split, "examples": len(examples),
                "dataset_sha256": file_sha256(DATASET), "external": version("russian-tts-normalization")}
    if args.engine == "text":
        args.output.mkdir(parents=True)
        rows = evaluate_text(examples)
    else:
        synthesize, sample_rate, engine_metadata = load_engine(args)
        metadata.update(engine_metadata, seed=args.seed, device=args.device,
                        reference_sha256=file_sha256(args.reference), asr_sha256=file_sha256(GIGAAM))
        args.output.mkdir(parents=True)
        rows = evaluate_audio(examples, args, synthesize, sample_rate)
    write_csv(args.output / "examples.csv", rows)
    write_csv(args.output / "summary.csv", summarize(rows))
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
