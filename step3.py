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
import json
from datetime import datetime

from common import mux_video_audio
from common import find_scene_a_files
from common import concat_mkv

from settings import VERSION

# from common import get_original_video_file4audio, get_original_video_file4video
from report_append import pack_json_into_mkv


def make_report(
        path_json_list,
        path_out="build/tvseries_video_fixer.report.json",
):
    list_info = list()
    path_json_list.sort()
    for path_json in path_json_list:
        name = os.path.basename(path_json)
        scene_v_num = name.replace(".json", "").replace('scene_v_', '')
        with open(path_json, "r") as f:
            json_data = json.load(f)
            json_data['scene_v'] = scene_v_num
            list_info.append(json_data)

    meta = {
        "about": "Файл-комментарий о работе tvseries_video_fixer",
        "program": {
            "name": "tvseries_video_fixer",
            "url": "https://github.com/PavelMSTU/tvseries_video_fixer",
            "version": VERSION,
        },
        # "input_files": {
        #     get_original_video_file4audio(): ,
        #
        # },
        "t": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "scene_count": len(list_info),
        "scene_v_list_info": list_info,
    }

    with open(path_out, "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=4)
    return meta

def main():

    files_a = find_scene_a_files()
    files_v = [
        file.replace('_a_', '_v_').replace('.avi', '.mkv')
        for file in files_a
    ]

    path_va_list = list()
    path_json_list = list()
    for file_a, file_v in zip(files_a, files_v):
        path_out = file_v.replace('_v_', '_va_')
        path_json = file_v.replace('.mkv', '.json')
        path_json_list.append(path_json)

        path_va_list.append(path_out)
        # if os.path.exists(path_out):
        #     print(f"Уже есть файл {path_out}")
        #     continue

        mux_video_audio(
            mkv_path=file_v,
            avi_path=file_a,
            path_out=path_out,
            overwrite=True
        )
        print(f"Перезапись {path_out}")

    path_out ="build/out.mkv"

    print("-------------")
    print(f"Объединяем файлы и записываем в {path_out}")
    concat_mkv(
        mkv_paths=path_va_list,
        path_out=path_out,

    )

    print("Создаём отчёт по объёдинённым файлам")
    meta = make_report(
        path_json_list=path_json_list,
        path_out="build/tvseries_video_fixer.report.json",
    )

    print(f"Записываем отчёт как meta внутрь {path_out}")
    pack_json_into_mkv(
        path_out,
        meta,
        json_name="tvseries_video_fixer.report.json",
    )

    print(f"Для проверки наличия файла-отчёта, введите команду:\n~$ mkvinfo {path_out}")
    print(f"Для извлечения файла-отчёта, введите команду:\n~$ mkvextract attachments {path_out} 1:tvseries_video_fixer.report.json")



if __name__ == "__main__":
    main()
    print("Done step3 !")
