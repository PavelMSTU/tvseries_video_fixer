"""
Первый шаг по работе
с файлами:
-- запуск ffmpeg для разборки анализируемого видео


Create at 28.11.2026 14:14
~//step1.py
"""

__author__ = 'pavelmstu'
__copyright__ = 'Free'
__license__ = 'Free, Russia'
__credits__ = [
    'pavelmstu',
]
__version__ = "20261128"

__status__ = "Develop"
# __status__ = "Production"

import os

from common import get_original_video_file4audio


import subprocess

def run_commands_sequential(commands):
    """
    Последовательно запускает список команд Bash.
    Если одна из команд завершается с ошибкой (returncode != 0),
    выполнение останавливается и выбрасывается RuntimeError.

    Параметры:
        commands — список строк, каждая строка — одна bash-команда.
                   Пример: ["echo 'start'", "sleep 2", "echo 'done'"]

    Возвращает:
        Список строк — stdout каждой успешно выполненной команды.
    """
    outputs = []
    for i, cmd in enumerate(commands, start=1):
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            check=False  # сами проверим returncode
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Команда #{i} завершилась с ошибкой:\n"
                f"  Команда: {cmd}\n"
                f"  Код возврата: {result.returncode}\n"
                f"  stderr: {result.stderr}"
            )
        outputs.append(result.stdout)
    return outputs


def main():


    avi_path = get_original_video_file4audio()

    gte_param = '0.05'

    min_seconds = 2.0

    # Нарезать на сцены и записать в файл build/scenes.log
    command1 = f"""ffmpeg -i {avi_path} -vf "select='gte(scene,{gte_param})',showinfo" -fps_mode passthrough -f null - 2> build/scenes.log"""

    # Выбрать все временные промежутки из build/scenes.log и записать в build/times.txt
    command2 = """grep -o 'pts_time:[0-9.]*' build/scenes.log | sed 's/pts_time://' > build/times.txt"""

    # Нарезать на сцены
    command3 = f"""ffmpeg -i {avi_path}   -f segment   -segment_times "$(paste -sd, build/times.txt)"   -segment_time_delta 0.1   -reset_timestamps 1   -segment_list build/scenes.csv -segment_list_type csv   -c:v libx264 -crf 20 -preset veryfast   -c:a aac -b:a 192k   build/scene_a_%04d.avi"""

    commands = [
        command1,
        command2,
        # command3,
    ]

    try:
        outs = run_commands_sequential(commands)
        for o in outs:
            print(o)
    except RuntimeError as e:
        print("Ошибка:", e)

    # Убёрём слишком короткие сцены
    times = list()
    last = 0.0
    with open('build/times.txt', 'r') as fr:
        for line in fr:
            t = line.replace('\n', '')
            t = float(t)
            if t - last >= min_seconds:
                times.append(t)
                last = t
            else:
                continue
    with open('build/times.txt', 'w') as fw:
        times = [str(t) for t in times]
        fw.write(str('\n'.join(times)))

    commands = [
        # command1,
        # command2,
        command3,
    ]

    try:
        outs = run_commands_sequential(commands)
        for o in outs:
            print(o)
    except RuntimeError as e:
        print("Ошибка:", e)

    print("Step1 завершён.")



if __name__ == "__main__":
    main()
