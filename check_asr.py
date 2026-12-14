import argparse
import re
import tempfile
from pathlib import Path

from run_experiment import CRISPASR, GIGAAM, contains_target, transcribe


CONTROLS = (
    "до пятого мая",
    "до пять мая",
    "к двадцати участникам",
    "к двадцать участникам",
)


def split_recording(audio):
    import numpy as np
    import soundfile as sf

    samples, sample_rate = sf.read(audio, always_2d=True)
    frame_size = max(1, sample_rate // 50)
    peak = np.max(np.abs(samples), initial=0)
    threshold = peak * 0.02
    voiced_frames = [start for start in range(0, len(samples), frame_size)
                     if np.max(np.abs(samples[start:start + frame_size])) > threshold]
    if not voiced_frames:
        raise ValueError("Запись пустая или без сигнала")

    first_frame = last_frame = voiced_frames[0]
    spans = []
    for frame in voiced_frames[1:]:
        if frame - last_frame > 0.65 * sample_rate:
            spans.append((first_frame, last_frame))
            first_frame = frame
        last_frame = frame
    spans.append((first_frame, last_frame))
    if len(spans) != len(CONTROLS):
        raise ValueError(f"Нашлось фрагментов: {len(spans)}. Нужны четыре фразы с паузами или четыре WAV.")
    padding = sample_rate // 5
    clips = [samples[max(0, start - padding):end + frame_size + padding] for start, end in spans]
    return clips, sample_rate


def main():
    import soundfile as sf

    parser = argparse.ArgumentParser(description="Проверка GigaAM на четырех контрольных фразах")
    parser.add_argument("audio", type=Path, nargs="+", help="Один WAV с паузами или четыре WAV по порядку")
    parser.add_argument("--asr-bin", type=Path, default=CRISPASR)
    parser.add_argument("--asr-model", type=Path, default=GIGAAM)
    args = parser.parse_args()
    if len(args.audio) not in (1, len(CONTROLS)):
        parser.error("Передайте один WAV с паузами или четыре WAV по порядку")

    with tempfile.TemporaryDirectory() as directory:
        if len(args.audio) == 1:
            clips, sample_rate = split_recording(args.audio[0])
            recordings = zip(clips, [sample_rate] * len(clips), strict=True)
        else:
            recordings = (sf.read(audio) for audio in args.audio)
        total = 0
        for index, (expected, (clip, sample_rate)) in enumerate(zip(CONTROLS, recordings, strict=True), 1):
            audio = Path(directory) / f"control-{index}.wav"
            sf.write(audio, clip, sample_rate)
            transcript = transcribe(audio, args.asr_bin.absolute(), args.asr_model.absolute())
            correct = contains_target(transcript, expected)
            total += correct
            print(f"{index}. {expected} -> {re.sub(r'\s+', ' ', transcript)} ({'совпало' if correct else 'расхождение'})")
    print(f"Совпало {total} из {len(CONTROLS)}")
    return int(total != len(CONTROLS))


if __name__ == "__main__":
    raise SystemExit(main())
