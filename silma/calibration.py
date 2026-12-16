"""Katseen kalibrointi: "tästä kohdasta katsottuna silmä katsoo suoraan minuun".

Tasaisella näytöllä piirretty silmä näyttää katsovan katsojaa silloin, kun
pupilli on keskellä, katsojan paikasta riippumatta (ns. Mona Lisa -ilmiö).
Fyysisesti oikea kulma, esim. 15° ylös, kun kasvot ovat kameran akselin
yläpuolella, näyttää ruudulla siltä, että silmä katsoo katsojan ohi.

Kalibrointi tallentaa katsojan *sijainnin* sivu- ja pystysuunnassa
(metreinä), ei kulmaa. Silmä käyttäytyy kuin se olisi siirretty suoraan
katsojan eteen: kun katsoja peruuttaa kauemmas samalla linjalla, silmä
katsoo yhä suoraan häneen, ja sivuttaisliikkeen kulma loivenee etäisyyden
kasvaessa. Kiinteä kulmakorjaus toimisi vain kalibrointietäisyydellä.

Oikeassa 3D-lelussa tätä ei tarvita (ilmiötä ei ole), mutta samalla voi
tarvittaessa korjata mekanismin pienen asennusvirheen.
"""

from __future__ import annotations

import json
from math import atan2, hypot
from pathlib import Path

CALIBRATION_FILE = Path(__file__).resolve().parent.parent / ".kalibrointi.json"
NONE = (0.0, 0.0)


def calibration_point(target) -> tuple:
    """Kohteen sivu- ja pystysijainti (m) silmään nähden kalibrointihetkellä."""
    return target.position_m[0], target.position_m[1]


def apply_calibration(target, offset: tuple) -> tuple | None:
    """Kohteen kulmat (yaw, pitch), kun silmän nollakohta on siirretty
    kalibrointipisteen kohdalle. `target` on face_tracker.Target tai None."""
    if target is None:
        return None
    x = target.position_m[0] - offset[0]
    y = target.position_m[1] - offset[1]
    z = target.position_m[2]
    return atan2(x, z), atan2(y, hypot(x, z))


def load_calibration(path: Path = CALIBRATION_FILE) -> tuple:
    """Vanha kulmamuotoinen kalibrointi ({"yaw", "pitch"}) ohitetaan:
    se on kalibroitava uudelleen."""
    try:
        data = json.loads(path.read_text())
        return float(data["x"]), float(data["y"])
    except (OSError, ValueError, KeyError, TypeError):
        return NONE


def save_calibration(offset: tuple, path: Path = CALIBRATION_FILE) -> None:
    try:
        path.write_text(json.dumps({"x": offset[0], "y": offset[1]}))
    except OSError:
        pass
