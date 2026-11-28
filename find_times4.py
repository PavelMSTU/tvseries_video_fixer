"""
Create at 28.11.2026 17:29
~//find_times4.py
"""

__author__ = 'pavelmstu'
__credits__ = [
    'pavelmstu',
]
__version__ = "20261128"

# __status__ = "Develop"

__status__ = "Production"
import cv2
import numpy as np
import subprocess, json


# ---------- базовые утилиты ----------

def _probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", "-show_streams", path],
        capture_output=True, text=True).stdout
    info = json.loads(out)
    duration = float(info["format"]["duration"])
    return duration


_POP16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)


def _popcnt(x):
    """Число единичных бит в массиве uint64."""
    return (_POP16[x & 0xFFFF] + _POP16[(x >> 16) & 0xFFFF] +
            _POP16[(x >> 32) & 0xFFFF] + _POP16[(x >> 48) & 0xFFFF])


def _dct_basis(n):
    k = np.arange(n, dtype=np.float64)
    D = np.cos(np.pi * (2 * k[:, None] + 1) * k[None, :] / (2 * n))
    D[0] *= 1 / np.sqrt(2)
    return D * np.sqrt(2 / n)


_D32 = _dct_basis(32)


def _pack_bits(bits):
    """(9, 64) bool -> (9,) uint64."""
    return np.packbits(bits.astype(np.uint8), axis=-1).view(np.uint64).reshape(-1)


# ---------- извлечение признаков ----------

def _frame_features(frame):
    """
    Признаки одного кадра: для каждого из 9 квадратов — pHash (форма)
    и средний HSV (цвет). Возвращает (hashes (9,) uint64, colors (9,3) float32).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    small = cv2.resize(gray, (96, 96))
    hsv_s = cv2.resize(hsv, (96, 96))
    hashes = np.zeros((9, 64), dtype=bool)
    colors = np.zeros((9, 3), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            y0, x0 = i * 32, j * 32
            cell = small[y0:y0 + 32, x0:x0 + 32].astype(np.float64)
            f = _D32 @ cell @ _D32.T          # 2D DCT
            block = f[:8, :8].flatten()
            hashes[i * 3 + j] = block > np.median(block[1:])   # без DC-коэффициента
            colors[i * 3 + j] = hsv_s[y0:y0 + 32, x0:x0 + 32].mean(axis=(0, 1))
    return _pack_bits(hashes), colors


def _avi_samples(path, seg_len, n_samples):
    """
    Семплирует первые seg_len секунд AVI.
    Возвращает (times (N,), hashes (N,9) uint64, colors (N,9,3)).
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть {path}")
    sample_times = np.linspace(0.0, max(seg_len - 0.05, 0.0), n_samples)
    picked = {}   # индекс семпла -> (отклонение, кадр)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t > seg_len + 0.5:
                break
            j = int(np.argmin(np.abs(sample_times - t)))
            dev = abs(sample_times[j] - t)
            if dev <= 0.15 and (j not in picked or dev < picked[j][0]):
                picked[j] = (dev, frame)
            if len(picked) == n_samples:
                break
    finally:
        cap.release()
    if not picked:
        raise RuntimeError("Не удалось прочитать ни одного кадра AVI.")
    order = sorted(picked)
    times = sample_times[order]
    feats = [_frame_features(picked[j][1]) for j in order]
    hashes = np.stack([f[0] for f in feats])
    colors = np.stack([f[1] for f in feats])
    return times, hashes, colors


def _mkv_window_features(path, win_start, win_end):
    """
    Признаки всех кадров MKV внутри окна (с небольшим запасом по краям).
    Возвращает (timestamps (F,), hashes (F,9) uint64, colors (F,9,3)).
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть {path}")
    ts, hashes, colors = [], [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t < win_start - 0.3:
                continue
            if t > win_end + 0.5:
                break
            h, c = _frame_features(frame)
            ts.append(t)
            hashes.append(h)
            colors.append(c)
    finally:
        cap.release()
    if not ts:
        raise RuntimeError("Не удалось прочитать кадры MKV в заданном окне.")
    return np.array(ts), np.stack(hashes), np.stack(colors)


def _in_ignored(t, windows):
    """True, если время t (округлённое до 0.1 с) попадает в один из диапазонов."""
    t_rounded = round(t, 1)
    for a, b in windows:
        if a <= t_rounded <= b:
            return True
    return False



# ---------- главная функция ----------


def find_avi_in_mkv_phash(avi_path, mkv_path, window=None,
                          step=0.05, color_weight=0.6, color_sigma=0.3,
                          ignore_windows=None, verbose=True):
    """
    Ищет AVI-фрагмент внутри окна MKV сравнением перцептивных хешей 3x3 сетки.

    Каждый кадр делится на 9 квадратов; сравниваются форма (DCT-pHash,
    устойчива к пережатию, кропу и логотипу) и цвет (средний HSV по квадрату,
    мягкий штраф — цветам разрешено отличаться, но не сильно).
    Сравнение ведётся по первым min(3, dur_avi) секундам AVI.

    Параметры:
        avi_path, mkv_path — пути к файлам.
        window      — окно поиска в MKV (start, end) в секундах или None.
        step        — шаг сетки поиска в секундах (0.05).
        color_weight — вес цветовой составляющей относительно формы.
        color_sigma — «терпимость» к разнице цветов (меньше — строже).
        ignore_windows — список кортежей (a, b) в секундах: участки MKV,
                         внутри которых (с точностью 0.1 с) не могут оказаться
                         ни start, ни end результата. Например:
                         [(20.0, 27.4), (31.0, 38.4)].
        verbose     — печатать промежуточную информацию.

    Возвращает:
        (start, end, confidence): границы фрагмента в MKV в секундах
        (округлены до 0.1 с) и уверенность 0..1.
        (None, None, 0.0), если фрагмент не помещается в окно
        или все смещения запрещены ignore_windows.
    """
    if ignore_windows is None:
        ignore_windows = []
    ignore_windows = [(float(a), float(b)) for a, b in ignore_windows]
    for a, b in ignore_windows:
        if a >= b:
            raise ValueError(f"Некорректное окно игнорирования: ({a}, {b}).")

    dur_mkv = _probe(mkv_path)
    dur_avi = _probe(avi_path)

    if window is None:
        win_start, win_end = 0.0, dur_mkv
    else:
        win_start = max(0.0, float(window[0]))
        win_end = min(dur_mkv, float(window[1]) if len(window) > 1 else dur_mkv)
    if win_start >= win_end:
        raise ValueError("Окно поиска пустое: start >= end.")

    seg_len = min(dur_avi, 3.0)
    if seg_len > win_end - win_start:
        if verbose:
            print(f"Сравниваемый участок ({seg_len:.2f} с) длиннее окна "
                  f"({win_end - win_start:.2f} с).")
        return None, None, 0.0

    # 1. Признаки AVI (первые seg_len секунд)
    n_samples = int(min(16, max(8, round(seg_len * 5))))
    T, Hq, Cq = _avi_samples(avi_path, seg_len, n_samples)
    if verbose:
        print(f"AVI: {n_samples} семплов на первых {seg_len:.2f} с")

    # 2. Признаки MKV внутри окна
    if verbose:
        print("Извлекаю признаки кадров MKV в окне...")
    ts, Hm, Cm = _mkv_window_features(mkv_path, win_start, win_end)
    if verbose:
        print(f"MKV: {len(ts)} кадров в окне")

    offsets = np.arange(win_start, win_end - seg_len + step, step)
    if len(offsets) == 0:
        return None, None, 0.0

    # 3. Векторное сопоставление по всем смещениям (чанками по памяти)
    scores = np.zeros(len(offsets), dtype=np.float64)
    CHUNK = 512
    for s in range(0, len(offsets), CHUNK):
        o = offsets[s:s + CHUNK]
        want = o[:, None] + T[None, :]                       # (M, N)
        idx = np.clip(np.searchsorted(ts, want.ravel()), 0, len(ts) - 1)
        idx = idx.reshape(want.shape)

        # форма: Хэмминг по 9 хешам, на каждый квадрат отдельно
        X = Hm[idx] ^ Hq[None, :, :]                         # (M, N, 9)
        shape_sq = _popcnt(X) / 64.0                         # (M, N, 9) 0..1

        # цвет: мягкое расстояние HSV по 9 квадратам
        Csel = Cm[idx]                                       # (M, N, 9, 3)
        dh = np.abs(Cq[None, :, :, 0] - Csel[..., 0])
        dh = np.minimum(dh, 180.0 - dh) / 90.0               # круговая разница тона
        ds = np.abs(Cq[None, :, :, 1] - Csel[..., 1]) / 255.0
        dv = np.abs(Cq[None, :, :, 2] - Csel[..., 2]) / 255.0
        cd = np.sqrt(dh ** 2 + ds ** 2 + dv ** 2)
        color_cost = cd / (cd + color_sigma)                 # (M, N, 9)

        # цена на квадрат: форма + цвет, затем среднее по квадратам и семплам
        cell_cost = shape_sq + color_weight * color_cost     # (M, N, 9)
        scores[s:s + len(o)] = cell_cost.mean(axis=(1, 2))   # (M,)

    # 4. Маскирование запрещённых смещений и выбор пика
    valid = np.ones(len(offsets), dtype=bool)
    for i, off in enumerate(offsets):
        if _in_ignored(off, ignore_windows) or \
           _in_ignored(off + dur_avi, ignore_windows):
            valid[i] = False

    if not valid.any():
        if verbose:
            print("Все смещения окна запрещены ignore_windows.")
        return None, None, 0.0

    masked = np.where(valid, scores, np.inf)
    k = int(np.argmin(masked))

    # Параболическое уточнение — только по валидным соседям
    delta = 0.0
    if 0 < k < len(masked) - 1 and valid[k - 1] and valid[k + 1]:
        y0, y1, y2 = masked[k - 1], masked[k], masked[k + 1]
        denom = y0 - 2 * y1 + y2
        if denom > 1e-12:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))
    elif k > 0 and valid[k - 1]:
        y0, y1 = masked[k - 1], masked[k]
        delta = float(np.clip((y0 - y1) / step * 0.4, -1.0, 0.0)) \
            if y0 < y1 else 0.0
    elif k < len(masked) - 1 and valid[k + 1]:
        y1, y2 = masked[k], masked[k + 1]
        delta = float(np.clip((y1 - y2) / step * 0.4, 0.0, 1.0)) \
            if y2 < y1 else 0.0

    start = win_start + (k + delta) * step
    end = start + dur_avi

    # Результат гарантированно вне запрещённых окон (округляем как в проверке)
    start = round(start, 1)
    end = round(end, 1)

    cost_norm = scores[k] / (1.0 + color_weight)   # средняя цена на квадрат
    rel = scores[k] / (np.median(scores) + 1e-9)   # отличимость от фона
    confidence = float(np.exp(-((cost_norm / 0.22) ** 2)))
    if rel > 0.85:
        confidence *= 0.5   # минимум слабо выделяется на фоне окна

    if verbose:
        order = np.argsort(masked)[:3]
        print("Топ-3 смещения:")
        for j in order:
            print(f"  t={j * step + win_start:8.2f} с, цена={masked[j]:.3f}")
        print(f"Цена лучшего: {masked[k]:.3f} "
              f"(на квадрат: {cost_norm:.3f}), выделяемость: {rel:.2f}")
        print(f"Confidence: {confidence:.2f}")

    return start, end, confidence


def find_avi_in_mkv_phash_OLD(avi_path, mkv_path, window=None,
                          step=0.05, color_weight=0.6, color_sigma=0.3,
                          max_sec_param=0.7,
                          verbose=True):
    """
    Ищет AVI-фрагмент внутри окна MKV сравнением перцептивных хешей 3x3 сетки.

    Каждый кадр делится на 9 квадратов; сравниваются форма (DCT-pHash,
    устойчива к пережатию, кропу и логотипу) и цвет (средний HSV по квадрату,
    мягкий штраф — цветам разрешено отличаться, но не сильно).
    Сравнение ведётся по первым min(3, dur_avi) секундам AVI.

    Параметры:
        avi_path, mkv_path — пути к файлам.
        window      — окно поиска в MKV (start, end) в секундах или None.
        step        — шаг сетки поиска в секундах (0.05).
        color_weight — вес цветовой составляющей относительно формы.
        color_sigma — «терпимость» к разнице цветов (меньше — строже).
        verbose     — печатать промежуточную информацию.

    Возвращает:
        (start, end, confidence): границы фрагмента в MKV в секундах и
        уверенность 0..1. (None, None, 0.0), если фрагмент не помещается в окно.
    """
    dur_mkv = _probe(mkv_path)
    dur_avi = _probe(avi_path)

    if window is None:
        win_start, win_end = 0.0, dur_mkv
    else:
        win_start = max(0.0, float(window[0]))
        win_end = min(dur_mkv, float(window[1]) if len(window) > 1 else dur_mkv)
    if win_start >= win_end:
        raise ValueError("Окно поиска пустое: start >= end.")

    seg_len = min(dur_avi, max_sec_param)
    if seg_len > win_end - win_start:
        if verbose:
            print(f"Сравниваемый участок ({seg_len:.2f} с) длиннее окна "
                  f"({win_end - win_start:.2f} с).")
        return None, None, 0.0

    # 1. Признаки AVI (первые seg_len секунд)
    n_samples = int(min(16, max(8, round(seg_len * 5))))
    T, Hq, Cq = _avi_samples(avi_path, seg_len, n_samples)
    if verbose:
        print(f"AVI: {n_samples} семплов на первых {seg_len:.2f} с")

    # 2. Признаки MKV внутри окна
    if verbose:
        print("Извлекаю признаки кадров MKV в окне...")
    ts, Hm, Cm = _mkv_window_features(mkv_path, win_start, win_end)
    if verbose:
        print(f"MKV: {len(ts)} кадров в окне")

    offsets = np.arange(win_start, win_end - seg_len + step, step)
    if len(offsets) == 0:
        return None, None, 0.0

    # 3. Векторное сопоставление по всем смещениям (чанками по памяти)
    scores = np.zeros(len(offsets), dtype=np.float64)
    CHUNK = 512
    for s in range(0, len(offsets), CHUNK):
        o = offsets[s:s + CHUNK]
        want = o[:, None] + T[None, :]                       # (M, N)
        idx = np.clip(np.searchsorted(ts, want.ravel()), 0, len(ts) - 1)
        idx = idx.reshape(want.shape)

        # форма: Хэмминг по 9 хешам, на каждый квадрат отдельно
        X = Hm[idx] ^ Hq[None, :, :]                         # (M, N, 9)
        shape_sq = _popcnt(X) / 64.0                         # (M, N, 9) 0..1

        # цвет: мягкое расстояние HSV по 9 квадратам
        Csel = Cm[idx]                                       # (M, N, 9, 3)
        dh = np.abs(Cq[None, :, :, 0] - Csel[..., 0])
        dh = np.minimum(dh, 180.0 - dh) / 90.0               # круговая разница тона
        ds = np.abs(Cq[None, :, :, 1] - Csel[..., 1]) / 255.0
        dv = np.abs(Cq[None, :, :, 2] - Csel[..., 2]) / 255.0
        cd = np.sqrt(dh ** 2 + ds ** 2 + dv ** 2)
        color_cost = cd / (cd + color_sigma)                 # (M, N, 9)

        # цена на квадрат: форма + цвет, затем среднее по квадратам и семплам
        cell_cost = shape_sq + color_weight * color_cost     # (M, N, 9)
        scores[s:s + len(o)] = cell_cost.mean(axis=(1, 2))   # (M,)

    # 4. Лучшее смещение + параболическое уточнение
    k = int(np.argmin(scores))
    delta = 0.0
    if 0 < k < len(scores) - 1:
        y0, y1, y2 = scores[k - 1], scores[k], scores[k + 1]
        denom = y0 - 2 * y1 + y2
        if denom > 1e-12:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))
    start = win_start + (k + delta) * step
    end = start + dur_avi

    cost_norm = scores[k] / (len(T) * 9 * (1.0 + color_weight))  # средняя цена на квадрат
    rel = scores[k] / (np.median(scores) + 1e-9)                 # отличимость от фона
    confidence = float(np.exp(-((cost_norm / 0.22) ** 2)))
    if rel > 0.85:
        confidence *= 0.5   # минимум слабо выделяется на фоне окна

    if verbose:
        order = np.argsort(scores)[:3]
        print("Топ-3 смещения:")
        for j in order:
            print(f"  t={j * step + win_start:8.2f} с, цена={scores[j]:.3f}")
        print(f"Цена лучшего: {scores[k]:.3f} "
              f"(на квадрат: {cost_norm:.3f}), выделяемость: {rel:.2f}")
        print(f"Confidence: {confidence:.2f}")

    return start, end, confidence
