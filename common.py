"""
Библиотека стандартных функций


Create at 28.11.2026 14:16
~//common.py
"""

__author__ = 'pavelmstu'
__copyright__ = 'Free'
__license__ = 'Free, Russia'
__credits__ = [
    'pavelmstu',
]
__version__ = "20261128"
__status__ = "Production"


import os



def get_original_video_file4video():
    """
    Выдать путь к оригинальному видео файлу
    :return:
    """
    path = "build/original_video_video.mkv"
    assert os.path.exists(path)
    return path

def get_original_video_file4audio():
    """
    Выдать путь к видео с аудио данными
    :return:
    """
    path  = "build/original_video_audio.avi"
    assert os.path.exists(path)
    return path


import subprocess
import json
import os


def get_video_duration(path):
    """
    Возвращает длительность видеофайла в секундах (float).

    Параметры:
        path — путь к видеофайлу (AVI, MKV, MP4 и т.д.)

    Возвращает:
        float — длительность в секундах.

    Бросает:
        FileNotFoundError — если файл не найден.
        RuntimeError — если ffprobe не смог прочитать файл.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл не найден: {path}")

    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Не удалось получить метаданные: {result.stderr}")

    data = json.loads(result.stdout)
    duration_str = data["format"]["duration"]
    return float(duration_str)

def find_scene_a_files():
    """
    Рекурсивно обходит папку root_dir и возвращает список полных путей
    к файлам, имена которых начинаются с 'scene_a_'.

    Параметры:
        root_dir — путь к корневой папке для поиска.

    Возвращает:
        Список строк (полные пути к файлам).
    """
    root_dir = "build/"
    prefix = "scene_a_"
    result = []

    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.startswith(prefix):
                # full_path = os.path.join(dirpath, filename)
                full_path = os.path.join(root_dir, filename)
                result.append(full_path)

    result.sort()
    return result

def mux_video_audio(mkv_path, avi_path, path_out, overwrite=True):
    """
    Создаёт новый MKV: видео из mkv_path, аудио из avi_path.

    Параметры:
        mkv_path — путь к файлу-источнику видео.
        avi_path — путь к файлу-источнику аудио.
        path_out — путь для сохранения результата (рекомендуется .mkv).
        overwrite — True: перезаписывать существующий файл.

    Возвращает path_out. Бросает RuntimeError при ошибке ffmpeg.
    """
    if not os.path.exists(mkv_path):
        raise FileNotFoundError(f"Файл не найден: {mkv_path}")
    if not os.path.exists(avi_path):
        raise FileNotFoundError(f"Файл не найден: {avi_path}")
    if os.path.exists(path_out) and not overwrite:
        raise FileExistsError(f"Файл уже существует: {path_out}")

    cmd = [
        "ffmpeg",
        "-hide_banner", "-loglevel", "error",
        "-y" if overwrite else "-n",
        "-i", mkv_path,      # вход 0: видео
        "-i", avi_path,      # вход 1: аудио
        "-map", "0:v:0",     # видео — первый видеопоток MKV
        "-map", "1:a:0",     # аудио — первая звуковая дорожка AVI
        "-c", "copy",        # без перекодирования: потоки копируются как есть
        "-avoid_negative_ts", "make_zero",
        path_out,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg завершился с ошибкой:\n{result.stderr}")

    return path_out


import subprocess
import os
import tempfile


def concat_mkv(mkv_paths, path_out, overwrite=True):
    """
    Объединяет несколько MKV-файлов в один, записывает результат в path_out.

    Параметры:
        mkv_paths — список путей к исходным MKV в порядке склейки.
        path_out  — путь для сохранения результата (рекомендуется .mkv).
        overwrite — True: перезаписывать существующий файл.

    Возвращает path_out. Бросает ValueError при пустом списке,
    RuntimeError при ошибке ffmpeg.
    """
    if not mkv_paths:
        raise ValueError("Список файлов пуст.")

    for p in mkv_paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Файл не найден: {p}")
    if os.path.exists(path_out) and not overwrite:
        raise FileExistsError(f"Файл уже существует: {path_out}")

    # Список для concat-демуксера: строки "file 'путь'"

    list_path = 'concat_mkv_list.txt'

    with open(list_path, "w", encoding="utf-8") as f:
        for p in mkv_paths:
            # Экранируем одинарные кавычки в путях
            f.write(f"file '{p.replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n")
        # list_path = f.name

    try:
        cmd = [
            "ffmpeg",
            "-hide_banner", "-loglevel", "error",
            "-y" if overwrite else "-n",
            "-f", "concat", "-safe", "0",
            "-i", list_path,
            "-map", "0:v:0", "-map", "0:a?",
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            path_out,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg завершился с ошибкой:\n{result.stderr}")
    finally:
        os.unlink(list_path)

    return path_out
