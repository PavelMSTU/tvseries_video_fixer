"""
Create at 28.11.2026 16:55
~//find_times3.py
"""

__author__ = 'pavelmstu'
__credits__ = [
    'pavelmstu',
]
__version__ = "20261128"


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
    fps = None
    for s in info["streams"]:
        if s.get("codec_type") == "video":
            n, d = s["avg_frame_rate"].split("/")
            fps = float(n) / float(d)
    return duration, fps


def _read_frame(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0) * 1000)
    ok, frame = cap.read()
    return frame if ok else None


def _grad_energy(gray_small):
    """Нормированная энергия градиентов кадра (устойчива к кропу/качеству)."""
    gx = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1)
    g = cv2.magnitude(gx, gy)
    return g / (g.mean() + 1e-6)


def _prep(gray, size=(160, 90)):
    return cv2.resize(gray, size).astype(np.float32)


# ---------- профили движения ----------

def _coarse_profile(path, duration, sample_fps=4.0):
    """Грубый профиль движения по 1-секундным корзинам. Принимает путь к файлу."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть {path}")
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, 0)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(src_fps / sample_fps)))
        n_bins = int(duration) + 2
        sums, counts = np.zeros(n_bins), np.zeros(n_bins)
        prev, idx = None, 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                g = _prep(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                grad = _grad_energy(g)
                t = idx / src_fps
                if prev is not None:
                    b = min(int(t), n_bins - 1)
                    sums[b] += np.abs(grad - prev).mean()
                    counts[b] += 1
                prev = grad
            idx += 1
    finally:
        cap.release()
    prof = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
    return prof


def _fine_profile(cap, t0, t1, bin_s=0.05):
    """
    Мелкозернистый профиль изменения картинки в интервале [t0, t1].
    Возвращает (сигнал по корзинам bin_s, число фактических точек).
    """
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t0, 0) * 1000)
    n_bins = max(1, int(round((t1 - t0) / bin_s)) + 1)
    sums, counts = np.zeros(n_bins), np.zeros(n_bins)
    prev = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t > t1 + bin_s:
            break
        g = _prep(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        grad = _grad_energy(g)
        b = int((t - t0) / bin_s)
        if b < 0 or b >= n_bins:
            continue
        if prev is not None:
            sums[b] += np.abs(grad - prev).mean()
            counts[b] += 1
        prev = grad
    prof = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
    return prof, int(counts.sum() > 0)


def _normalize(sig):
    sig = np.asarray(sig, dtype=np.float64)
    return (sig - sig.mean()) / (sig.std() + 1e-9)


def _cross_corr(query, target):
    """Нормированная скользящая корреляция; возвращает (массив корреляций)."""
    q, t = _normalize(query), _normalize(target)
    if len(q) < 2 or len(t) < len(q):
        return np.zeros(0)
    corr = np.correlate(t, q, mode="valid")
    return corr / (len(q) * 1.0)


def _parabolic_peak(corr, k):
    """Суб-бинное уточнение пика параболой. Возвращает дробный индекс."""
    if 0 < k < len(corr) - 1:
        y0, y1, y2 = corr[k - 1], corr[k], corr[k + 1]
        denom = y0 - 2 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) <= 1.0:
                return k + delta
    return float(k)


# ---------- лица, губы, глаза ----------

_FACE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_EYE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml")


def _face_signal(cap, t0, t1, bin_s=0.05, sample_fps=10.0):
    """
    Сигналы активности губ (нижняя треть лица) и глаз по времени.
    Возвращает (mouth_signal, eye_signal, доля кадров с найденным лицом).
    """
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / sample_fps)))
    n_bins = max(1, int(round((t1 - t0) / bin_s)) + 1)
    m_sums, m_cnt = np.zeros(n_bins), np.zeros(n_bins)
    e_sums, e_cnt = np.zeros(n_bins), np.zeros(n_bins)
    faces, frames = 0, 0

    cap.set(cv2.CAP_PROP_POS_MSEC, max(t0, 0) * 1000)
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t > t1 + bin_s:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            scale = 320.0 / max(w, 1)
            small = cv2.resize(gray, (int(w * scale), int(h * scale)))
            faces_cv = _FACE.detectMultiScale(small, 1.1, 5, minSize=(40, 40))
            b = int((t - t0) / bin_s)
            if b < 0 or b >= n_bins:
                idx += 1
                continue
            frames += 1
            if len(faces_cv):
                faces += 1
                # самое большое лицо
                x, y, fw, fh = max(faces_cv, key=lambda r: r[2] * r[3])
                mouth = small[y + int(fh * 0.62): y + fh, x: x + fw]
                eyes_zone = small[y: y + int(fh * 0.42), x: x + fw]
                m_act = _grad_energy(cv2.resize(mouth, (64, 24))).std()
                e_act = _grad_energy(cv2.resize(eyes_zone, (64, 24))).std()
                m_sums[b] += m_act
                m_cnt[b] += 1
                e_sums[b] += e_act
                e_cnt[b] += 1
        idx += 1
    mouth = np.where(m_cnt > 0, m_sums / np.maximum(m_cnt, 1), 0.0)
    eye = np.where(e_cnt > 0, e_sums / np.maximum(e_cnt, 1), 0.0)
    return mouth, eye, (faces / frames if frames else 0.0)


def _sync_lag(sig_avi, sig_mkv, t_mkv_start, max_lag_s=0.6, bin_s=0.05):
    """
    Ищет лаг (в секундах), при котором сигналы AVI и MKV лучше всего совпадают.
    Возвращает (лаг_сек, коэффициент корреляции) или (None, 0).
    """
    q = _normalize(sig_avi)
    if len(q) < 8:
        return None, 0.0
    lag_bins = int(max_lag_s / bin_s)
    best_lag, best_c = None, -1.0
    for l in range(-lag_bins, lag_bins + 1):
        seg = sig_mkv[max(0, l): max(0, l) + len(q)]
        if len(seg) < len(q) * 0.8:
            continue
        s = _normalize(seg[:len(q)])
        c = float(np.corrcoef(q, s)[0, 1])
        if np.isnan(c):
            continue
        if c > best_c:
            best_c, best_lag = c, l
    if best_lag is None:
        return None, 0.0
    return best_lag * bin_s, best_c


# ---------- точная проверка кадрами (ORB) ----------

_ORB = cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=10)
_MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


def _match_inliers(f_avi, f_mkv):
    if f_avi is None or f_mkv is None:
        return 0
    g1 = cv2.cvtColor(f_avi, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(f_mkv, cv2.COLOR_BGR2GRAY)
    k1, d1 = _ORB.detectAndCompute(g1, None)
    k2, d2 = _ORB.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return 0
    matches = _MATCHER.knnMatch(d1, d2, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return 0
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return int(mask.sum()) if mask is not None else 0


def _orb_check(cap_avi, cap_mkv, t_avi0, t_mkv0, dur_avi):
    """ORB-инлайеры в трёх точках фрагмента — независимая проверка совпадения."""
    times = [t for t in (0.3, dur_avi / 2, dur_avi - 0.3) if 0 <= t < dur_avi]
    total = 0
    for t in times:
        fa = _read_frame(cap_avi, t_avi0 + t)
        fb = _read_frame(cap_mkv, t_mkv0 + t)
        total += _match_inliers(fa, fb)
    return total


def _fmt(x):
    return f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{x % 60:05.2f}"


# ---------- главная функция ----------

def find_avi_in_mkv(avi_path, mkv_path, window=None,
                    coarse_top=20, verbose=True):
    """
    Определяет положение AVI-фрагмента внутри MKV с точностью ~0.05 с.
    Работает при кропе, смене разрешения, пережатии и логотипе.
    Учитывает синхронизацию по губам и глазам, если в кадре есть лица.

    Параметры:
        avi_path   — путь к AVI (кандидат).
        mkv_path   — путь к MKV (источник).
        window     — окно поиска в MKV: None или (start, end) в секундах.
        coarse_top — число грубых кандидатов для точной проверки.
        verbose    — печатать промежуточную информацию.

    Возвращает:
        (start, end, confidence):
            start, end — границы сцены в MKV в секундах (всегда лучший кандидат
                         из найденных, если фрагмент помещается в окно);
            confidence — уверенность 0..1: >0.6 — надёжное совпадение,
                         0.3..0.6 — спорное, <0.3 — совпадение маловероятно.
        (None, None, 0.0) — только если AVI длиннее окна поиска.
    """
    dur_mkv, _ = _probe(mkv_path)
    dur_avi, _ = _probe(avi_path)

    if window is None:
        win_start, win_end = 0.0, dur_mkv
    else:
        win_start = max(0.0, float(window[0]))
        win_end = min(dur_mkv, float(window[1]) if len(window) > 1 else dur_mkv)
    if win_start >= win_end:
        raise ValueError("Окно поиска пустое: start >= end.")
    if dur_avi > win_end - win_start:
        if verbose:
            print(f"AVI ({dur_avi:.2f} с) длиннее окна "
                  f"({win_end - win_start:.2f} с) — разместить невозможно.")
        return None, None, 0.0

    bin_s = 0.05

    # 1. Грубый поиск
    prof_mkv = _coarse_profile(mkv_path, dur_mkv)
    prof_avi = _coarse_profile(avi_path, dur_avi)
    sub = prof_mkv[int(win_start):int(np.ceil(win_end))].copy()
    corr_coarse = _cross_corr(prof_avi, sub)
    if len(corr_coarse) == 0:
        return None, None, 0.0
    order = np.argsort(corr_coarse)[::-1]
    peaks, taken = [], np.zeros_like(corr_coarse, dtype=bool)
    for i in order:
        if any(taken[max(0, i - 5):i + 6]):
            continue
        peaks.append(i)
        taken[max(0, i - 5):i + 6] = True
        if len(peaks) >= coarse_top:
            break

    cap_mkv = cv2.VideoCapture(mkv_path)
    cap_avi = cv2.VideoCapture(avi_path)

    # 2. Точное выравнивание каждого кандидата по мелкому профилю
    pad = 2.0
    candidates = []
    for pk in peaks:
        p = pk + int(win_start)
        seg_t0 = max(win_start, p - pad)
        seg_t1 = min(win_end, p + dur_avi + pad)
        prof_seg, ok_seg = _fine_profile(cap_mkv, seg_t0, seg_t1, bin_s)
        prof_q, ok_q = _fine_profile(cap_avi, 0.0, dur_avi, bin_s)
        if not ok_seg or not ok_q:
            continue
        corr = _cross_corr(prof_q, prof_seg)
        if len(corr) == 0:
            continue
        k = int(np.argmax(corr))
        k_f = _parabolic_peak(corr, k)
        offset = seg_t0 + k_f * bin_s
        score = corr[k]
        candidates.append((score, offset))

    if verbose:
        print(f"Грубых кандидатов проверено: {len(candidates)}")
        for s, o in sorted(candidates, reverse=True)[:5]:
            print(f"  t={_fmt(o)}, точность профиля={s:.2f}")

    if not candidates:
        cap_avi.release(); cap_mkv.release()
        return None, None, 0.0

    # 3. Синхронизация по губам и глазам
    best = max(candidates)
    score, offset = best
    lip_bonus, lip_used = 0.0, False
    try:
        m_a, e_a, fr_a = _face_signal(cap_avi, 0.0, dur_avi, bin_s)
        m_m, e_m, fr_m = _face_signal(cap_mkv, max(0, offset - 0.6),
                                      offset + dur_avi + 0.6, bin_s)
        if fr_a > 0.2 and fr_m > 0.2:
            lag_m, c_m = _sync_lag(m_a, m_m, offset - 0.6)
            lag_e, c_e = _sync_lag(e_a, e_m, offset - 0.6)
            if verbose:
                print(f"Лип-синк: губы corr={c_m:.2f} лаг={lag_m}, "
                      f"глаза corr={c_e:.2f} лаг={lag_e}")
            votes = []
            if lag_m is not None and c_m > 0.5:
                votes.append((lag_m, c_m))
            if lag_e is not None and c_e > 0.5:
                votes.append((lag_e, c_e))
            if votes:
                # если сигналы согласуются с профилем — усиливаем уверенность;
                # если расходятся менее чем на 0.6 с и корреляция сильная — корректируем
                w = sum(c for _, c in votes)
                lag = sum(l * c for l, c in votes) / w
                lip_used = True
                if abs(lag) <= 0.6:
                    offset += lag
                    lip_bonus = min(c_m, c_e) if votes else 0.0
    except Exception as e:
        if verbose:
            print(f"Анализ лиц пропущен: {e}")

    # 4. Независимая проверка кадрами и итоговая уверенность
    inliers = _orb_check(cap_avi, cap_mkv, 0.0, offset, dur_avi)
    orb_score = min(1.0, inliers / 120.0)
    prof_score = min(1.0, max(score, 0.0) * 1.5)
    confidence = 0.55 * prof_score + 0.45 * orb_score
    if lip_used:
        confidence = min(1.0, confidence + 0.15 * lip_bonus)

    cap_avi.release()
    cap_mkv.release()

    start, end = offset, offset + dur_avi
    if verbose:
        verdict = ("надёжное совпадение" if confidence > 0.6 else
                   "спорное совпадение" if confidence > 0.3 else
                   "совпадение маловероятно, это лучший из найденных")
        print(f"\nORB-инлайеры: {inliers}")
        print(f"✔ {verdict} (confidence={confidence:.2f})")
        print(f"Начало в MKV: {_fmt(start)}")
        print(f"Конец в MKV:  {_fmt(end)}")
    return start, end, confidence
