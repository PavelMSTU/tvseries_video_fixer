"""
Create at 28.11.2026 14:34
~//step2.py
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


from find_times import find_avi_in_mkv as find_avi_in_mkv_dummy
# from find_times2 import find_avi_in_mkv
from find_times3 import find_avi_in_mkv
from find_times4 import find_avi_in_mkv_phash

from common import get_video_duration

from extract_mkv import cut_mkv

from common import get_original_video_file4video


import os


from common import find_scene_a_files


def cycle():

    seek = 0.0
    diff = 0.0

    param_left = 3.0
    param_right = 15.0

    paths = find_scene_a_files()

    for path_scene_a in paths:
        print("-----------------------------")
        # path_scene_a = 'build/scene_a_0001.avi'
        assert os.path.exists(path_scene_a)

        length = get_video_duration(path_scene_a)

        mkv_path = get_original_video_file4video()

        path_scene_v = path_scene_a.replace('_a_', '_v_').replace('.avi', '.mkv')

        if os.path.exists(path_scene_v):
            # этот файл уже записан, идём дальше
            print(f"Уже записан {path_scene_v}")
            with open("build/last_seek.txt", "r") as fr:
                seek = fr.read()
                seek = float(seek)
            continue

        window_in = [seek-param_left, seek + length + param_right]
        if window_in[0] < 0.0:
            window_in[0] = 0.0

        # start, end, conf = find_avi_in_mkv(
        #     mkv_path=mkv_path,
        #     avi_path=path_scene_a,
        #     window=window_in,
        # )
        start, end, conf = find_avi_in_mkv_phash(
            mkv_path=mkv_path,
            avi_path=path_scene_a,
            window=window_in,
            step=0.05,
            color_weight=0.6,
            color_sigma=0.3,
        )


        if start is None:
            window_scene = find_avi_in_mkv_dummy(
                mkv_path=mkv_path,
                avi_path=path_scene_a,
                window=window_in,
                frame_sim_threshold=0.004,
            )
        if conf < 0.5:
            print(f"! Низкая вероятность для {path_scene_v}: {conf}")


        assert start
        assert end

        # Время должно совпадать, иначе у нас будет звук "рваться".
        end = start + length

        # двигаем расхождение, чтобы примерно попадали...
        if diff > 0.2:
            end -= 0.1
        elif diff < -0.2:
            end += 0.1

        seek = end
        with open("build/last_seek.txt", 'w', encoding='utf-8') as f:
            f.write(str(seek))

        cut_mkv(
            mkv_path=mkv_path,
            start=start,
            end=end,
            path_out=path_scene_v,
            # reencode=True,
            overwrite=True,
        )

        length_check = get_video_duration(path_scene_v)
        print(f"Расхождение по времени: {length_check - length}. Итоговое diff: {diff}")
        if (length_check - length) >= 0.07:
            diff += diff + length_check - length
        assert abs(length_check - length) <= 0.10


        print(f"Запись {path_scene_v}")

    print("----")
    print("Готов step2 !")


if __name__ == "__main__":
    cycle()
