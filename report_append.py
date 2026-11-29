"""
Вайб-код для добавления JSON-а внутрь MKV



Create at 29.11.2026 22:29
~//report_append.py
"""

__author__ = 'pavelmstu'
__credits__ = [
    'pavelmstu',
]
__version__ = "20261129"

__status__ = "Vibe"

import json
import os
import shutil
import subprocess
import tempfile


def _require_tool(name):
    """Проверяет, что утилита из MKVToolNix установлена."""
    if shutil.which(name) is None:
        raise RuntimeError(
            f"Утилита '{name}' не найдена. Установите пакет mkvtoolnix: "
            f"sudo apt install mkvtoolnix"
        )


def pack_json_into_mkv(
        video_path,
        json_data,
        json_name,
        out_path=None,
):
    """
    Вкладывает произвольный JSON в контейнер MKV как вложение (attachment).

    :param video_path: путь к исходному MKV
    :param json_data:  питоновский объект (dict, list, ...) или строка с JSON
    :param out_path:   куда записать результат; по умолчанию — временный файл
                       рядом, затем замена исходного
    :return: путь к итоговому файлу
    """
    _require_tool("mkvmerge")

    video_path = os.path.abspath(video_path)
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Видео не найдено: {video_path}")

    # Сериализуем и валидируем JSON заранее
    if isinstance(json_data, (dict, list)):
        payload = json.dumps(json_data, ensure_ascii=False, indent=2)
    elif isinstance(json_data, str):
        payload = json_data
        json.loads(payload)  # проверка валидности — упадём до записи в MKV
    else:
        raise TypeError("json_data должен быть dict/list или строкой с JSON")

    work_dir = tempfile.mkdtemp(prefix="mkv_json_")
    tmp_json = os.path.join(work_dir, json_name)
    with open(tmp_json, "w", encoding="utf-8") as f:
        f.write(payload)

    # Куда писать: либо указанный путь, либо временный (с заменой исходника)
    replacing = out_path is None
    target = os.path.abspath(out_path) if out_path else \
        os.path.join(work_dir, "out.mkv")

    cmd = [
        "mkvmerge",
        "-o", target,
        "--title", f"meta:{json_name}", # пояснение в заголовке контейнера
        "--attachment-description", "JSON-метаданные для всех сцен",
        "--attachment-mime-type", "application/json",
        "--attach-file", tmp_json,
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"mkvmerge не справился:\n{result.stderr}")

    if replacing:
        # Временный файл ещё используется mkvextract'ом? Нет — процесс завершён.
        shutil.move(target, video_path)
        target = video_path

    shutil.rmtree(work_dir, ignore_errors=True)
    return target


def extract_json_from_mkv(video_path):
    """
    Извлекает первое JSON-вложение из MKV и возвращает распарсенный объект.

    :return: dict/list из JSON или None, если вложения нет
    """
    _require_tool("mkvmerge")

    # Ищем JSON-вложение среди всех
    cmd = ["mkvmerge", "-J", os.path.abspath(video_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Не удалось прочитать контейнер:\n{result.stderr}")

    info = json.loads(result.stdout)
    attachments = info.get("attachments", [])

    json_attach = next(
        (a for a in attachments
         if a.get("content type") == "application/json"
         or str(a.get("file name", "")).lower().endswith(".json")),
        None,
    )
    if json_attach is None:
        return None

    uid = json_attach["id"]  # в -J это уникальный UID вложения

    work_dir = tempfile.mkdtemp(prefix="mkv_json_")
    try:
        out_file = os.path.join(work_dir, json_attach["file name"])
        cmd = ["mkvextract", "attachments", os.path.abspath(video_path),
               str(uid), out_file]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"mkvextract не справился:\n{result.stderr}")

        with open(out_file, encoding="utf-8") as f:
            return json.load(f)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
