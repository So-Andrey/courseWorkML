import argparse
import csv
import hashlib
import json
import re
import subprocess
from importlib.metadata import version
from pathlib import Path

from normalize import normalize_text


ROOT = Path(__file__).resolve().parent
OMNIVOICE_REPO = "k2-fsa/OmniVoice"
OMNIVOICE_REVISION = "c5fdb5ccb189668d56333f77ba2629f4cd7535f4"
CRISPASR = ROOT / ".local/crispasr-linux-x86_64/crispasr"
GIGAAM = ROOT / ".local/models/gigaam-v3-rnnt-q8_0.gguf"
VARIANTS = ("raw", "builtin", "context")
REFERENCE_TEXT = "Сегодня мы отправимся на прогулку по тихому городу и заглянем в старый парк."
STEPS = 32


def transcribe(audio, binary, model, threads=4):
    output = audio.with_suffix(".asr")
    result = subprocess.run(
        [str(binary), "--backend", "gigaam", "-m", str(model), "-l", "ru", "-t", str(threads),
         "-f", str(audio), "-otxt", "-of", str(output), "-np", "-nt"],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode:
        raise RuntimeError(f"Ошибка CrispASR при обработке {audio}: {result.stderr.strip() or result.stdout.strip()}")
    return output.with_suffix(".asr.txt").read_text(encoding="utf-8").strip()


def contains_target(transcript, expected):
    def words(value):
        return " ".join(re.findall(r"[а-я0-9]+", value.lower().replace("ё", "е")))

    return f" {words(expected)} " in f" {words(transcript)} "


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def summarize(results):
    summary = []
    for category in ["all", *sorted({row["category"] for row in results})]:
        subset = [row for row in results if category == "all" or row["category"] == category]
        baseline = {
            variant: {row["id"]: row["match"] for row in subset if row["variant"] == variant}
            for variant in ("raw", "builtin")
        }
        for variant in VARIANTS:
            group = [row for row in subset if row["variant"] == variant]
            correct = sum(row["match"] for row in group)
            metrics = {
                "category": category,
                "variant": variant,
                "correct": correct,
                "total": len(group),
                "match_rate": round(correct / len(group), 6),
            }
            for name, matches in baseline.items():
                metrics[f"fixed_vs_{name}"] = sum(row["match"] and not matches[row["id"]] for row in group)
                metrics[f"broken_vs_{name}"] = sum(not row["match"] and matches[row["id"]] for row in group)
            summary.append(metrics)
    return summary


def plot_summary(path, summary):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    categories = {"all": "Все примеры", "date": "Даты", "quantity": "Количества"}
    labels = {"raw": "Без обработки", "builtin": "Штатная обработка", "context": "Правила с учетом контекста"}
    groups = [category for category in categories if any(row["category"] == category for row in summary)]
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for index, variant in enumerate(VARIANTS):
        positions = [number + (index - 1) * 0.24 for number in range(len(groups))]
        rows = [row for row in summary if row["variant"] == variant]
        bars = ax.bar(positions, [row["match_rate"] * 100 for row in rows], 0.24, label=labels[variant])
        ax.bar_label(bars, labels=[f"{row['correct']}/{row['total']}" for row in rows], padding=3)
    ax.set_xticks(range(len(groups)), [categories[group] for group in groups])
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Совпадения с ожидаемым чтением, %")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3)
    fig.savefig(path, dpi=150)


def parse_args():
    parser = argparse.ArgumentParser(description="Сравнение трех способов подготовки текста для OmniVoice")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--limit", type=int, help="Число примеров для пробного запуска")
    parser.add_argument("--output", type=Path, required=True, help="Новая папка для результатов")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ref-audio", type=Path)
    parser.add_argument("--ref-text")
    parser.add_argument("--asr-bin", type=Path, default=CRISPASR)
    parser.add_argument("--asr-model", type=Path, default=GIGAAM)
    args = parser.parse_args()
    if bool(args.ref_audio) != bool(args.ref_text):
        parser.error("Передайте --ref-audio и --ref-text вместе")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным")
    for path in (args.asr_bin, args.asr_model, args.ref_audio):
        if path is not None and not path.is_file():
            parser.error(f"Файл не найден: {path}")
    if args.output.exists():
        parser.error(f"Папка уже существует: {args.output}")
    return args


def main():
    args = parse_args()

    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from omnivoice import OmniVoice

    dataset = ROOT / "data/sentences.csv"
    with dataset.open(newline="", encoding="utf-8") as file:
        examples = [row for row in csv.DictReader(file) if row["split"] == args.split][:args.limit]

    model_dir = snapshot_download(OMNIVOICE_REPO, revision=OMNIVOICE_REVISION)
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    model = OmniVoice.from_pretrained(model_dir, device_map=args.device, dtype=dtype)
    audio_dir = args.output / "audio"
    audio_dir.mkdir(parents=True)
    reference = args.ref_audio
    reference_text = args.ref_text
    if reference is None:
        reference = audio_dir / "reference.wav"
        reference_text = REFERENCE_TEXT
        torch.manual_seed(args.seed)
        audio = model.generate(text=reference_text, language="Russian", num_step=STEPS)[0]
        sf.write(reference, audio, model.sampling_rate)
    prompt = model.create_voice_clone_prompt(ref_audio=str(reference), ref_text=reference_text)

    metadata = {
        "split": args.split,
        "example_count": len(examples),
        "seed": args.seed,
        "device": args.device,
        "num_step": STEPS,
        "omnivoice": version("omnivoice"),
        "omnivoice_revision": OMNIVOICE_REVISION,
        "dataset_sha256": file_sha256(dataset),
        "asr_model": args.asr_model.name,
        "asr_sha256": file_sha256(args.asr_model),
        "reference_sha256": file_sha256(reference),
        "voice": "user_reference" if args.ref_audio else "synthetic_reference",
    }
    (args.output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    results = []
    for index, row in enumerate(examples):
        for variant in VARIANTS:
            text = normalize_text(row["text"]) if variant == "context" else row["text"]
            torch.manual_seed(args.seed + index)
            audio = model.generate(
                text=text, language="Russian", voice_clone_prompt=prompt,
                normalize_text=variant == "builtin", num_step=STEPS,
            )[0]
            audio_path = audio_dir / f"{row['id']}-{variant}.wav"
            sf.write(audio_path, audio, model.sampling_rate)
            transcript = transcribe(audio_path, args.asr_bin.absolute(), args.asr_model.absolute())
            results.append({**row, "variant": variant, "input": text, "transcript": transcript,
                            "match": int(contains_target(transcript, row["expected"]))})

    write_csv(args.output / "examples.csv", results)
    summary = summarize(results)
    write_csv(args.output / "summary.csv", summary)
    plot_summary(args.output / "accuracy.png", summary)


if __name__ == "__main__":
    main()
