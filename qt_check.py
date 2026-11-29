"""
Create at 28.11.2026 21:23
~//qt_check.py
"""

__author__ = 'pavelmstu'
__credits__ = [
    'pavelmstu',
]
__version__ = "20261128"

# __status__ = "Develop"
__status__ = "Production"


import os

# GStreamer-бэкенд Qt Multimedia плохо дружит с Wayland и vaapisink.
# Принудительно работаем через X11 и софтовый xvimagesink.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("QT_GSTREAMER_WIDGET_VIDEOSINK", "xvimagesink")

import sys

import subprocess
import tempfile
import os


from PyQt5.QtCore import Qt, QTimer, QUrl
from PyQt5.QtWidgets import (QApplication, QDialog, QHBoxLayout, QVBoxLayout,
                             QLabel, QPushButton, QWidget)
from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent, QAudioOutput
from PyQt5.QtMultimediaWidgets import QVideoWidget


def _to_temp_mp4(avi_path):
    """Перекодирует AVI во временный MP4 для показа в Qt (быстрое превью)."""
    tmp = os.path.join(tempfile.gettempdir(),
                       f"qt_preview_{os.getpid()}.mp4")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", avi_path,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k",
        tmp,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Не удалось перекодировать AVI:\n{result.stderr}")
    return tmp

class SyncCompareDialog(QDialog):
    """Диалог сравнения двух видео: слева AVI, справа MKV, синхронное
    воспроизведение со звуком обеих дорожек, поле комментария и кнопки."""

    def __init__(self, avi_path, mkv_path, comment, parent=None):
        super().__init__(parent)

        avi_path = os.path.abspath(avi_path)
        mkv_path = os.path.abspath(mkv_path)

        self.setWindowTitle("Сравнение видео")
        self.resize(1100, 520)

        self.player_avi = QMediaPlayer(None, QMediaPlayer.StreamPlayback)
        self.player_mkv = QMediaPlayer(None, QMediaPlayer.StreamPlayback)

        widget_avi = QVideoWidget()
        widget_mkv = QVideoWidget()
        self.player_avi.setVideoOutput(widget_avi)
        self.player_mkv.setVideoOutput(widget_mkv)

        # проблема с avi кодеками...
        # self.player_avi.setMedia(QMediaContent(QUrl.fromLocalFile(avi_path)))
        # GStreamer Qt-бэкенда часто не берёт AVI — перекодируем в MP4 для превью
        self._tmp_avi = _to_temp_mp4(avi_path)
        self.player_avi.setMedia(QMediaContent(QUrl.fromLocalFile(self._tmp_avi)))
        self.player_mkv.setMedia(QMediaContent(QUrl.fromLocalFile(mkv_path)))

        label_avi = QLabel("AVI")
        label_mkv = QLabel("MKV")
        for lbl in (label_avi, label_mkv):
            lbl.setAlignment(Qt.AlignCenter)

        row = QHBoxLayout()
        for lbl, w in ((label_avi, widget_avi), (label_mkv, widget_mkv)):
            box = QVBoxLayout()
            box.addWidget(lbl)
            box.addWidget(w)
            row.addLayout(box)

        memo = QLabel(comment)
        memo.setWordWrap(True)
        memo.setStyleSheet("padding: 8px; background: #f5f5f5;")

        btn_repeat = QPushButton("Повторить")
        btn_yes = QPushButton("Да")
        btn_no = QPushButton("Нет")
        btn_repeat.clicked.connect(self._repeat)
        btn_yes.clicked.connect(lambda: self.done(1))   # Accepted -> True
        btn_no.clicked.connect(lambda: self.done(0))    # Rejected -> False

        btns = QHBoxLayout()
        btns.addStretch()
        btns.addWidget(btn_repeat)
        btns.addWidget(btn_yes)
        btns.addWidget(btn_no)
        btns.addStretch()

        layout = QVBoxLayout(self)
        layout.addLayout(row, stretch=1)
        layout.addWidget(memo)
        layout.addLayout(btns)

        # Запуск обоих плееров с одной точки
        self.player_avi.setPosition(0)
        self.player_mkv.setPosition(0)
        self.player_avi.play()
        self.player_mkv.play()

        # Мягкая синхронизация: каждые 200 мс подтягиваем отстающего
        self.sync_timer = QTimer(self)
        self.sync_timer.timeout.connect(self._sync_players)
        self.sync_timer.start(200)

    def _sync_players(self):
        t_avi = self.player_avi.position()
        t_mkv = self.player_mkv.position()
        drift = t_avi - t_mkv
        if abs(drift) > 100:                      # рассинхрон больше 100 мс
            lead, laggard = ((self.player_avi, self.player_mkv) if drift > 0
                             else (self.player_mkv, self.player_avi))
            t_lead = lead.position()
            laggard.setPosition(max(t_lead - 50, 0))   # мягкая подтяжка
        # Оба закончили — останавливаем
        if (self.player_avi.state() == QMediaPlayer.StoppedState and
                self.player_mkv.state() == QMediaPlayer.StoppedState):
            self.sync_timer.stop()

    def _repeat(self):
        """Перематывает оба плеера на начало и запускает заново."""
        self.sync_timer.stop()

        for p in (self.player_avi, self.player_mkv):
            p.stop()
            p.setPosition(0)
            p.play()

        self.sync_timer.start(200)

    def keyPressEvent(self, event):
        # Удобство: Enter — "да", Esc — "нет"
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.done(1)
        elif event.key() == Qt.Key_Escape:
            self.done(0)
        else:
            super().keyPressEvent(event)


def compare_videos_dialog(mkv_path, avi_path, comment):
    """
    Открывает диалог: слева AVI, справа MKV, синхронное воспроизведение
    со звуком обоих файлов, под видео — строка comment, кнопки "Да"/"Нет".

    Возвращает True, если нажато "Да", False — если "Нет".
    """
    app = QApplication.instance() or QApplication(sys.argv)
    dlg = SyncCompareDialog(avi_path, mkv_path, comment)
    return dlg.exec_() == 1


if __name__ == "__main__":


    comment = """
Совпадает ли фрагмент?

Дополнительная информация:
* ...
* ...
    """

    ok = compare_videos_dialog("build/scene_v_0000.mkv", "build/scene_a_0000.avi", comment=comment)
    if ok:
        print("Пользователь подтвердил совпадение")
    else:
        print("Пользователь отверг совпадения")