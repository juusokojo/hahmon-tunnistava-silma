"""Koko ruudun näkymä: silmä täyttää ruudun, kamerakuva pienenä vasemmassa yläkulmassa."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .renderer import BG_BOTTOM, BG_TOP

WINDOW = "silma"
INSET_FRACTION = 0.22  # kamerakuvan leveys suhteessa ruudun leveyteen
MARGIN = 16
# Kameran näkökenttä koko ruudun tilassa: silmä luomineen täyttää ~90 %
# ruudun korkeudesta (ikkunanäkymässä 30°, jolloin ympärillä on tilaa).
FULLSCREEN_FOV_DEG = 21.7


def compose_fullscreen(eye, camera, info_lines: list, canvas_size: tuple, show_camera: bool = True):
    """Kokoa ruutu. `eye` on neliö, jonka tausta on sama liukuväri kuin
    ruudun reunoilla, joten skaalattuna ruudun korkuiseksi saumaa ei näy."""
    w, h = canvas_size
    canvas = _background(w, h).copy()

    side = min(w, h)
    big = cv2.resize(eye, (side, side), interpolation=cv2.INTER_CUBIC)
    x0, y0 = (w - side) // 2, (h - side) // 2
    canvas[y0 : y0 + side, x0 : x0 + side] = big

    text_y = MARGIN
    if show_camera and camera is not None:
        iw = max(80, int(w * INSET_FRACTION))
        ih = int(camera.shape[0] * iw / camera.shape[1])
        inset = cv2.resize(camera, (iw, ih), interpolation=cv2.INTER_AREA)
        canvas[MARGIN : MARGIN + ih, MARGIN : MARGIN + iw] = inset
        cv2.rectangle(canvas, (MARGIN - 1, MARGIN - 1), (MARGIN + iw, MARGIN + ih), (200, 200, 200), 1)
        text_y = MARGIN + ih
    if show_camera:
        for i, text in enumerate(info_lines):
            cv2.putText(canvas, text, (MARGIN, text_y + 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (220, 220, 220), 1, cv2.LINE_AA)
    return canvas


@lru_cache(maxsize=4)
def _background(w: int, h: int):
    grad = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    column = (BG_TOP * (1 - grad) + BG_BOTTOM * grad).astype(np.uint8)
    return np.ascontiguousarray(np.broadcast_to(column, (h, w, 3)))


def open_window(fullscreen: bool, size: tuple, name: str = WINDOW) -> None:
    # FREERATIO: ikkuna ei lukitu ensimmäisen kuvan kuvasuhteeseen, joten
    # sen koko kertoo ruudun koon ja kuva tehdään juuri sen kokoiseksi.
    # GUI_NORMAL piilottaa Linuxin Qt-työkalurivin (macOS:llä sitä ei ole).
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(name, *size)
    set_fullscreen(fullscreen, name)


def set_fullscreen(on: bool, name: str = WINDOW) -> None:
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)


def window_size(fallback: tuple, name: str = WINDOW) -> tuple:
    """Ikkunan nykyinen sisäkoko. Koko ruudun tilaan siirtyminen kestää
    macOS:llä hetken, joten kokoa kysytään joka kuvalla."""
    try:
        _, _, w, h = cv2.getWindowImageRect(name)
    except cv2.error:
        return fallback
    return (w, h) if w > 200 and h > 200 else fallback
