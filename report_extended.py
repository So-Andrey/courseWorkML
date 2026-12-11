import argparse
import csv
import json
from pathlib import Path

from run_experiment import write_csv


STAGES = {"text": "До озвучки", "omni": "OmniVoice и GigaAM", "xtts": "XTTS-v2 и GigaAM"}
VARIANTS = {"raw": "Без обработки", "original_rules": "Первые правила",
            "external": "Готовый нормализатор", "context": "Расширенные правила"}


def load_run(directory):
    with (directory / "examples.csv").open(encoding="utf-8", newline="") as file:
        rows = {(row["id"], row["variant"]): int(row["match"]) for row in csv.DictReader(file)}
    meta = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    return rows, meta


def compare(runs):
    text, text_meta = runs["text"]
    ids = sorted({item for item, _ in text})
    omni_meta = runs["omni"][1]
    comparison = []
    for engine in ("omni", "xtts"):
        audio, meta = runs[engine]
        if (meta["engine"] != engine or meta["split"] != text_meta["split"]
                or meta["dataset_sha256"] != text_meta["dataset_sha256"]
                or {item for item, _ in audio} != set(ids)):
            raise ValueError(f"Набор примеров отличается у {engine}")
        if any(meta[key] != omni_meta[key] for key in ("reference_sha256", "asr_sha256")):
            raise ValueError("Нужны один голосовой образец и одна модель распознавания")
        for variant in ("external", "context"):
            before = [text[item, variant] for item in ids]
            after = [audio[item, variant] for item in ids]
            baseline = [audio[item, "raw"] for item in ids]
            comparison.append({
                "engine": engine, "variant": variant, "examples": len(ids),
                "text_matches": sum(before), "audio_matches": sum(after),
                "text_only": sum(x and not y for x, y in zip(before, after, strict=True)),
                "audio_only": sum(y and not x for x, y in zip(before, after, strict=True)),
                "fixed_vs_raw": sum(y and not x for x, y in zip(baseline, after, strict=True)),
                "broken_vs_raw": sum(x and not y for x, y in zip(baseline, after, strict=True)),
            })
    return comparison


def plot(path, runs):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 4.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3, sharey=True)
    colors = {"raw": "#3a72ad", "original_rules": "#9a9fa4", "external": "#df8549", "context": "#2a886c"}
    for ax, (stage, title) in zip(axes, STAGES.items(), strict=True):
        rows, _ = runs[stage]
        keys = [key for key in VARIANTS if any(variant == key for _, variant in rows)]
        values = [[value for (_, variant), value in rows.items() if variant == key] for key in keys]
        bars = ax.bar(range(len(keys)), [100 * sum(group) / len(group) for group in values],
                      color=[colors[key] for key in keys], width=0.65)
        ax.bar_label(bars, labels=[f"{sum(group)}/{len(group)}" for group in values], padding=3)
        ax.set_title(title)
        ax.set_xticks(range(len(keys)), [VARIANTS[key].replace(" ", "\n", 1) for key in keys])
        ax.set_ylim(0, 112)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Совпадения с ожидаемым чтением, %")
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description="Сводка сравнения OmniVoice и XTTS-v2")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    runs = {stage: load_run(args.directory / stage) for stage in STAGES}
    write_csv(args.directory / "comparison.csv", compare(runs))
    plot(args.directory / "comparison.png", runs)


if __name__ == "__main__":
    main()
