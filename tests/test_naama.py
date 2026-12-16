from math import degrees, radians

import numpy as np
import pytest

from naama.renderer import EYE_X_M, FaceRenderer, eye_angles
from silma.behavior import EyeState, lid_angles
from silma.config import GazeConfig, LidConfig

LIMITS = GazeConfig()


def test_eyes_converge_on_near_viewer_and_are_parallel_far_away():
    # Katsoja suoraan edessä: vasen silmä (x < 0) kääntyy oikealle, oikea vasemmalle.
    left = eye_angles(0.0, 0.0, 0.3, -EYE_X_M, LIMITS)[0]
    right = eye_angles(0.0, 0.0, 0.3, EYE_X_M, LIMITS)[0]
    assert left > radians(4) and right < -radians(4)
    assert left == pytest.approx(-right)
    far = eye_angles(0.0, 0.0, 5.0, -EYE_X_M, LIMITS)[0]
    assert degrees(far) < 0.5


def test_both_eyes_follow_side_target():
    yaw = radians(20)
    left = eye_angles(yaw, 0.0, 1.0, -EYE_X_M, LIMITS)[0]
    right = eye_angles(yaw, 0.0, 1.0, EYE_X_M, LIMITS)[0]
    assert left > yaw > right > radians(15)  # molemmat kohti kohdetta, vasen hieman enemmän


def _open_state(**kw):
    up, lo = lid_angles(LidConfig(), 1.0, 0.0)
    return EyeState(upper_lid=up, lower_lid=lo, **kw)


def _pupil_x(img, half):
    """Pupillin x-keskikohta. Haetaan vain silmien korkeudelta pään sisältä,
    jottei tumma tausta sekoitu pupilliin."""
    n = img.shape[0]
    eye_row = int(n / 2 * (1 + 0.7 / 4.3))  # silmien keskikohta (y = 0) kuvassa
    band = img[eye_row - n // 8 : eye_row + n // 8]
    x0, x1 = (int(n * 0.2), n // 2) if half == "left" else (n // 2, int(n * 0.8))
    ys, xs = np.nonzero(band[:, x0:x1].max(axis=2) < 40)
    return xs.mean() + x0


def test_face_is_symmetric_and_pupils_follow_yaw():
    r = FaceRenderer(200)
    img = r.render(_open_state(), distance=5.0)
    assert img.shape == (200, 200, 3)
    # Suoraan eteen katsottaessa pupillit ovat peilikuvat toisistaan.
    assert _pupil_x(img, "left") == pytest.approx(199 - _pupil_x(img, "right"), abs=1)
    turned = r.render(_open_state(yaw=radians(25)), distance=5.0)
    for half in ("left", "right"):
        assert _pupil_x(turned, half) > _pupil_x(img, half) + 3
