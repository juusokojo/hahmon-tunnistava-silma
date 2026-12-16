"""Pää ja kaksi silmää.

Silmät ovat täsmälleen samat kuin python -m silma -näkymässä (silma.renderer.EyeLayer).
Pää on ellipsoidi, josta silmät pullistuvat puoliksi esiin. Kumpikin silmä
kääntyy omasta paikastaan kohti katsojaa, joten lähellä olevaa katsottaessa
silmät kääntyvät hieman sisäänpäin (konvergenssi), kuten oikeat silmät.
"""

from __future__ import annotations

from dataclasses import replace
from math import atan2, hypot, radians, tan

import numpy as np

from silma.behavior import EyeState
from silma.config import GazeConfig
from silma.renderer import LID, EyeLayer, background, shade, view_rays

# Mittayksikkö on silmämunan säde.
EYE_X = 1.35  # silmien keskipisteet x = ±EYE_X
HEAD_CENTER = np.array([0.0, 0.7, -2.4])
HEAD_RADII = np.array([3.3, 3.9, 2.6])
HEAD = LID  # sama väri kuin luomilla, jolloin luomet ovat osa päätä

# Kuvarajaus: kamera katsoo pään keskikohtaa, ja pää mahtuu ruudun korkeuteen.
LOOK_AT = (0.0, 0.7, 0.0)
CAMERA_DISTANCE = 16.0
HALF_EXTENT = 4.3  # puolet kuvan korkeudesta silmän säteinä
FOV = 2 * atan2(HALF_EXTENT, CAMERA_DISTANCE)

# Silmien todellinen paikka metreinä, kun pää täyttää MacBookin ruudun
# korkeuden (~19,6 cm): ±EYE_X säteinä vastaa noin ±3 cm, eli silmien väli
# on suunnilleen ihmisen silmien väli.
SCREEN_HALF_HEIGHT_M = 0.098
EYE_X_M = EYE_X / HALF_EXTENT * SCREEN_HALF_HEIGHT_M


def ellipsoid_t(origin, dirs, center, radii):
    """Säteen ja ellipsoidin lähin etupuolen osuma: (osuiko, t, pinnan normaali,
    diskriminantti). Diskriminantti on reunalla nolla ja kasvaa sisäänpäin,
    joten sillä voi pehmentää ääriviivan."""
    o = (origin - center) / radii
    d = dirs / radii
    a = np.sum(d * d, axis=-1)
    b = d @ o
    c = o @ o - 1.0
    disc = b * b - a * c
    hit = disc > 0
    t = (-b - np.sqrt(np.where(hit, disc, 0))) / a
    hit &= t > 0
    p = origin - center + dirs * t[..., None]
    normal = p / (radii * radii)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return hit, t, normal, disc / a


def eye_angles(yaw: float, pitch: float, distance: float, eye_x: float, limits: GazeConfig) -> tuple:
    """Yhden silmän kulmat, kun katsejoukon keskikohta (silmien välissä)
    katsoo suuntaan (yaw, pitch) ja kohde on `distance` metrin päässä."""
    z = max(distance, 0.2)
    x = z * tan(yaw)
    y = tan(pitch) * hypot(x, z)
    dx = x - eye_x
    eye_yaw = atan2(dx, z)
    eye_pitch = atan2(y, hypot(dx, z))
    return (
        max(-limits.max_yaw, min(limits.max_yaw, eye_yaw)),
        max(-limits.max_pitch, min(limits.max_pitch, eye_pitch)),
    )


class FaceRenderer:
    def __init__(self, size: int = 400, big_layout: bool = True):
        self.size = size
        self.limits = GazeConfig()
        self.set_view(0.0, 0.0)

    def set_view(self, view_yaw: float, view_pitch: float) -> None:
        n = self.size
        origin, dirs = view_rays(n, FOV, CAMERA_DISTANCE, view_yaw, view_pitch, LOOK_AT)
        head_hit, head_t, normal, disc = ellipsoid_t(origin, dirs, HEAD_CENTER, HEAD_RADII)
        occluder = np.where(head_hit, head_t, np.inf)

        aa = 2 * HALF_EXTENT / n  # noin yhden pikselin pehmennys
        self._eyes = [EyeLayer(origin, dirs, (x, 0.0, 0.0), aa=aa, occluder_t=occluder) for x in (-EYE_X, EYE_X)]

        base = background(n)
        diffuse, spec = shade(normal, -dirs, 0.15, 12)
        head_rgb = HEAD * diffuse + spec
        # Ääriviivan pehmennys: noin pikselin levyinen siirtymä taustaan.
        # Lähellä reunaa disc ≈ 2 * etäisyys reunasta (ellipsoidin yksiköissä).
        pixel = 2 * HALF_EXTENT / n / HEAD_RADII.min()
        alpha = (np.clip(disc / (2 * pixel), 0, 1) * head_hit)[..., None].astype(np.float32)
        base += alpha * (head_rgb - base)
        for eye in self._eyes:
            eye.paint_static(base)
        self._base = base

    def render(self, state: EyeState, distance: float = 1.0) -> np.ndarray:
        img = self._base.copy()
        for eye, x_m in zip(self._eyes, (-EYE_X_M, EYE_X_M)):
            yaw, pitch = eye_angles(state.yaw, state.pitch, distance, x_m, self.limits)
            eye.paint(img, replace(state, yaw=yaw, pitch=pitch))
        return np.clip(img, 0, 255).astype(np.uint8)
