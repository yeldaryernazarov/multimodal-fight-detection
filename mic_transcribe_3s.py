#!/usr/bin/env python3
"""
Простой скрипт: слушает микрофон и печатает распознанную речь
в 3-секундных окнах, используя метод детекции слов из `a.py`.

Запуск (пример):
  python mic_transcribe_3s.py --whisper small
"""

import argparse
import sys
import time

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Mic transcript in 3s windows (from a.py detector)")
    parser.add_argument("--window", type=float, default=3.0, help="Длина окна в секундах (по умолчанию 3)")
    parser.add_argument("--chunk_ms", type=int, default=100, help="Чанк для pyaudio (по умолчанию 100мс)")
    parser.add_argument(
        "--whisper",
        type=str,
        default="small",
        choices=["tiny", "base", "small", "medium"],
        help="Размер whisper модели",
    )
    args = parser.parse_args()

    # Импортируем модуль, чтобы переиспользовать метод из `a.py`.
    # Важно: сначала меняем глобальные константы окна, затем создаём MicCapture.
    try:
        import a as audio_module  # noqa: F401
    except Exception as e:
        print(f"[ошибка] Не могу импортировать `a.py`: {e}", file=sys.stderr)
        return 1

    # Настраиваем 3-секундные окна (MicCapture использует эти глобальные константы).
    # В `a.py` в MicCapture `deque(maxlen=...)` требует целое число, поэтому приводим к int.
    audio_module.WINDOW_SECONDS = int(args.window)
    audio_module.OVERLAP_SECONDS = 0

    detector = audio_module.ProfanityDetector(model_size=args.whisper)
    if not getattr(detector, "ready", False):
        print("[ошибка] faster-whisper не установлен (или не загрузился).", file=sys.stderr)
        return 1

    capture = audio_module.MicCapture(sr=audio_module.SAMPLE_RATE, chunk_ms=args.chunk_ms)
    if not getattr(capture, "ready", False):
        print("[ошибка] Невозможно открыть микрофон (pyaudio/portaudio).", file=sys.stderr)
        return 1

    print(
        f"Слушаю микрофон. Окно={audio_module.WINDOW_SECONDS:g}с. "
        f"Ctrl+C для остановки."
    )

    capture.start()
    try:
        step_sec = float(audio_module.WINDOW_SECONDS - audio_module.OVERLAP_SECONDS)
        # Небольшая "разминка", чтобы в буфере накопилось аудио.
        time.sleep(step_sec)

        while True:
            audio = capture.get_window()
            # На всякий случай гарантируем float32.
            if not isinstance(audio, np.ndarray):
                audio = np.asarray(audio, dtype=np.float32)
            else:
                audio = audio.astype(np.float32, copy=False)

            result = detector.analyze(audio, sr=audio_module.SAMPLE_RATE)
            transcript = (result.get("transcript") or "").strip()

            ts = time.strftime("%H:%M:%S")
            if transcript:
                print(f"[{ts}] {transcript}")
            # Иначе молчим, чтобы не спамить тишиной.

            time.sleep(step_sec)
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        capture.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

