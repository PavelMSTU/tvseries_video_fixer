"""
Удаляет ненужное, оставляя только первоначальные видео и out.mkv


Create at 29.11.2026 13:30
~//step4.py
"""

__author__ = 'pavelmstu'
__credits__ = [
    'pavelmstu',
]
__version__ = "20261129"

__status__ = "Develop"

# __status__ = "Production"

import os

from common import get_original_video_file4audio, get_original_video_file4video

def main():
    if not os.path.exists("build/out.mkv"):
        print("Нет файла build/out.mkv. Запустите сначала step1, step2, step3.")
        return

    # if not os.path.exists("build/tvseries_video_fixer.report.json"):
    #     print("Нет файла build/tvseries_video_fixer.report.json. Запустите step3 ещё раз...")
    #     return

    correct = [
        'out.mkv',
        # 'tvseries_video_fixer.report.json',
        '.gitkeep',
        get_original_video_file4video().replace('build/', ''),
        get_original_video_file4audio().replace('build/', ''),
    ]
    for  dirpath, dirnames, filenames in os.walk("build"):
        for filename in filenames:
            if filename not in correct:
                path = os.path.join(dirpath, filename)
                os.remove(path)
                print(f"Удаляю {path}")

    print("-----------")
    print("Все temp файлы удалены. Переместите `out.mkv` в итоговую папку и переименуйте: `сезон+эпизод.mkv` вручную.")

if __name__ == "__main__":
    main()
