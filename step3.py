"""
Create at 28.11.2026 18:43
~//step3.py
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

from common import mux_video_audio
from common import find_scene_a_files
from common import concat_mkv

def main():

    files_a = find_scene_a_files()
    files_v = [
        file.replace('_a_', '_v_').replace('.avi', '.mkv')
        for file in files_a
    ]

    path_va_list = list()
    for file_a, file_v in zip(files_a, files_v):
        path_out = file_v.replace('_v_', '_va_')

        path_va_list.append(path_out)
        if os.path.exists(path_out):
            print(f"Уже есть файл {path_out}")
            continue

        mux_video_audio(
            mkv_path=file_v,
            avi_path=file_a,
            path_out=path_out,
            overwrite=True
        )
        print(f"Перезапись {path_out}")


    print("-------------")
    print("Объединяем файлы")
    concat_mkv(
        mkv_paths=path_va_list,
        path_out="build/out.mkv",

    )


if __name__ == "__main__":
    main()
