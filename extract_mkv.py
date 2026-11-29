"""
Функции извлечения данных из MKV

Create at 28.11.2026 14:49
~//extract_mkv.py
"""

__author__ = 'pavelmstu'
__copyright__ = 'Securitm LLC, 2025, https://securitm.ru/'
__license__ = 'Proprietary License, Russia'
__credits__ = [
    'pavelmstu',
]
__version__ = "20261128"

__status__ = "Develop"

import subprocess
import os


def cut_mkv(mkv_path, start, end, path_out, accurate=True, overwrite=True):
    """
    Вырезает фрагмент [start, end] из MKV.

    accurate=False — потоковое копирование (быстро, но точно только до
                     ближайшего ключевого кадра).
    accurate=True  — видео перекодируется с точностью до кадра,
                     аудио копируется без перекодирования (рекомендуемый режим).
    """
    if end <= start:
        raise ValueError(f"end ({end}) должен быть больше start ({start}).")

    if os.path.exists(path_out):
        if not overwrite:
            raise FileExistsError(f"Файл уже существует: {path_out}")
        else:
            os.remove(path_out)

    duration = max(end - start, 0.001)

    # Небольшой заход до точки старта нужен, чтобы декодер получил
    # предыдущий ключевой кадр и мог собрать самые первые кадры фрагмента
    lead = 1.0 if accurate else 0.0
    seek = max(start - lead, 0.0)

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if accurate:
        # Входной seek до ключевого кадра перед точкой старта,
        # точная привязка -ss до начала декодирования
        cmd += ["-ss", f"{seek:.6f}", "-i", mkv_path,
                "-ss", f"{start - seek:.6f}",  # точный выход после декодера
                "-t", f"{duration:.6f}"]
    else:
        cmd += ["-ss", f"{start:.6f}", "-i", mkv_path,
                "-t", f"{duration:.6f}"]

    cmd += ["-map", "0:v:0", "-map", "0:a?"]

    if accurate:
        # Точное перекодирование видео (небольшой кусок — быстро),
        # аудио копируем как есть — без потери качества
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "17",
                "-c:a", "copy"]
    else:
        cmd += ["-c", "copy"]

    cmd += ["-avoid_negative_ts", "make_zero", path_out]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg завершился с ошибкой:\n{result.stderr}")
    return path_out


def cut_mkv_OLD(mkv_path, start, end, path_out, reencode=False, overwrite=True):
    """
    Вырезает из MKV фрагмент [start, end] (секунды) вместе с видео и аудио
    и сохраняет его в path_out. Использует ffmpeg.

    Параметры:
        mkv_path  — путь к исходному MKV.
        start     — время начала фрагмента в секундах (float).
        end       — время конца фрагмента в секундах (float).
        path_out  — путь для сохранения результата (рекомендуется расширение .mkv).
        reencode  — False: потоковое копирование (быстро, точность до ключевого кадра);
                    True: перекодирование (точно до кадра, но медленнее).
        overwrite — True: перезаписывать существующий файл, False: не перезаписывать.

    Возвращает путь к выходному файлу. Бросает RuntimeError при ошибке ffmpeg.
    """
    if end <= start:
        raise ValueError(f"end ({end}) должен быть больше start ({start}).")

    if os.path.exists(path_out) and not overwrite:
        raise FileExistsError(f"Файл уже существует: {path_out}")

    # Границы: вырезаем [start; end), поэтому длительность = end - start
    # с небольшим запасом, чтобы не потерять последний кадр
    duration = max(end - start, 0.001)

    base_cmd = [
        "ffmpeg",
        "-hide_banner", "-loglevel", "error",
        # Кладём входную метку начала в 0, чтобы timestamps не «уезжали»
        "-ss", f"{start:.6f}",
        "-i", mkv_path,
        "-t", f"{duration:.6f}",
        "-map", "0:v:0",
        "-map", "0:a?",
        "-map", "0:s?",          # субтитры, если есть (необязательные потоки)
    ]

    if reencode:
        # Точная резка: перекодируем видео и звук
        cmd = base_cmd + [
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k",
            "-avoid_negative_ts", "make_zero",
            path_out,
        ]
    else:
        # Быстрая резка без перекодирования
        cmd = base_cmd + [
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            path_out,
        ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg завершился с ошибкой:\n{result.stderr}")

    return path_out
