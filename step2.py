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
__version__ = "20261130"

__status__ = "Production"

import json

import os
import shutil

from find_times4 import find_avi_in_mkv_phash

from common import get_video_duration
from common import get_original_video_file4video
from common import find_scene_a_files

from extract_mkv import cut_mkv

from qt_check import compare_videos_dialog

from dop_compare import compare_videos_proba

NOT_USE_DOP_COMPARE = True if os.getenv("NOT_USE_DOP_COMPARE", False) else False

FIRSTS_START = int(os.getenv('FIRSTS_START', 7))

def _bool(some):
    if some.lower() in ['0', 'false', '', '-']:
        return False
    return True

DISABLE_MANUAL = True if _bool(os.getenv("DISABLE_MANUAL", False)) else False

def save_info(
    path_scene_v_info,
    *,
    start,
    end,
    conf,
):
    info = {
        "start": start,
        "end": end,
        "conf": conf,
    }
    with open(path_scene_v_info, 'w') as f:
        json.dump(info, f)

def load_info(path_scene_v_info):
    if not os.path.exists(path_scene_v_info):
        return None, None, None
    with open(path_scene_v_info, 'r') as f:
        info = json.load(f)
        return info["start"], info["end"], info["conf"]

def cycle():
    global NOT_USE_DOP_COMPARE
    global FIRSTS_START

    # diff = 0.0
    last_start, last_end = 0.0, 0.0

    param_left = 4.0
    param_right = 25.0

    paths = find_scene_a_files()

    firsts = FIRSTS_START
    for path_scene_a in paths:
        print("-----------------------------")
        # path_scene_a = 'build/scene_a_0001.avi'
        assert os.path.exists(path_scene_a)

        length = get_video_duration(path_scene_a)

        mkv_path = get_original_video_file4video()

        path_scene_v = path_scene_a.replace('_a_', '_v_').replace('.avi', '.mkv')
        path_scene_v_info = path_scene_v.replace('.mkv', '.json')

        if os.path.exists(path_scene_v_info) and os.path.exists(path_scene_v):
            # этот файл уже записан, идём дальше
            print(f"Уже записан {path_scene_v}")
            last_start, last_end, _ = load_info(path_scene_v_info)
            continue

        window_in = [last_end-param_left, last_end + length + param_right]
        if window_in[0] < 0.0:
            window_in[0] = 0.0

        # start, end, conf = find_avi_in_mkv(
        #     mkv_path=mkv_path,
        #     avi_path=path_scene_a,
        #     window=window_in,
        # )

        ignore_windows = list()
        while True:

            if len(ignore_windows) == 1:
                # Первый отказ
                # Мы просто ПРОДОЛЖАЕМ поток.
                # И поэтому взводим conf до небес...
                start, end, conf = last_end, length, 2.0

                # надо бы посмотреть на итоговый результат...
                firsts += 1
            else:
                start, end, conf = find_avi_in_mkv_phash(
                    mkv_path=mkv_path,
                    avi_path=path_scene_a,
                    window=window_in,
                    step=0.05,
                    color_weight=0.6,
                    color_sigma=0.3,
                    ignore_windows=ignore_windows
                )

            if conf <= 0.1:
                print(f"! Низкая вероятность для {path_scene_v}: {conf}")

            assert start
            assert end

            # время не должно "засекаться" с предыдущим параметром
            # для самой-самой первой сцены это возможно не верно, контролируем руками перезапуском.
            # если мы долго не можем подобрать нужную сцену -- аналогично, плевать на перекрестие.
            if start < last_end and firsts < FIRSTS_START and len(ignore_windows) <= 2:
                print("fix start < last_end")
                start = last_end

            # Время должно совпадать, иначе у нас будет звук "рваться".
            end = start + length

            # двигаем расхождение, чтобы примерно попадали...
            # if diff > 0.2:
            #     end -= 0.1
            # elif diff < -0.2:
            #     end += 0.1

            # seek = end
            # with open("build/last_seek.txt", 'w', encoding='utf-8') as f:
            #     f.write(str(seek))

            path_scene_v_temp = path_scene_v.replace('.mkv', '.temp.mkv')

            cut_mkv(
                mkv_path=mkv_path,
                start=start,
                end=end,
                path_out=path_scene_v_temp,
                # reencode=True,
                overwrite=True,
            )

            time_str = f'{'0' if ((int(end) // 60) < 10) else ''}{int(end) // 60}:{'0' if ((int(end) % 60) < 10) else ''}{int(end) % 60}'

            COEF_BOUND = 0.05 if NOT_USE_DOP_COMPARE else 0.1

            if (firsts > 0 or (conf < 0.4 and length < 2.0) or conf <= COEF_BOUND) \
                    and not DISABLE_MANUAL:

                if NOT_USE_DOP_COMPARE:
                    conf_dop_compare = None
                else:
                    conf_dop_compare = compare_videos_proba(
                        mkv_path=path_scene_v_temp,
                        avi_path=path_scene_a,
                    )

                comment = f"""
{time_str}
Совпадает ли фрагмент?

Дополнительная информация:
* conf={conf}
* conf_dop_compare={conf_dop_compare}
* length={length}
* start={start}
* end={end}
* path_scene_a={path_scene_a}
* len(ignore_windows)={len(ignore_windows)}
                            """

                # Только короткие сцены нуждаются в доп.проверке.
                # или с ооочень низким conf
                if firsts > 0 or conf_dop_compare is None or conf_dop_compare < 0.500:
                    ok, start, end = compare_videos_dialog(
                        path_scene_v_temp,
                        path_scene_a,
                        original_mkv_path=mkv_path,
                        comment=comment,
                        last_end=last_end,
                        in_start=start,
                        in_end=end,
                    )
                    if ok:
                        # только если результат понравился, уменьшаем ok
                        firsts -= 1
                    elif firsts <= 0:
                        # нужно же проверить результат ?
                        firsts = 1
                else:
                    ok = True
            else:
                ok = True

            if ok:
                break
            else:
                print("Пользователь отверг совпадения")
                ignore_windows.append((start, end))
                os.remove(path_scene_v_temp)
                continue

        length_check = get_video_duration(path_scene_v_temp)
        # перемещаем temp файл в НЕ temp
        shutil.move(path_scene_v_temp, path_scene_v)

        # print(f"Расхождение по времени: {length_check - length}. Итоговое diff: {diff}")
        # if (length_check - length) >= 0.07:
        #     diff += diff + length_check - length
        assert abs(length_check - length) <= 0.12

        save_info(
            path_scene_v_info,
            start=start,
            end=end,
            conf=conf,
        )
        last_start, last_end = start, end

        print(f"Запись {path_scene_v}")
        print(f"{time_str}")

    print("----")
    print("Готов step2 !")


if __name__ == "__main__":
    cycle()
