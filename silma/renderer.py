"""Silmän 3D-simulaattori ilman grafiikkakirjastoja.

Malli vastaa tulostettavaa mekanismia: silmämuna (pallo, r = 1) pyörii
kahden akselin varassa, ja kaksi luomikuorta (pallonkuoret, r = LID_R)
kiertyvät vaaka-akselin ympäri. Koska kaikki pinnat ovat palloja ja
kamera on paikallaan, säteiden osumapisteet lasketaan kerran
(`set_view`), ja jokainen kuva on pelkkiä numpy-pistetuloja -> nopea
myös Raspberry Pi:llä.
"""

from math import cos, radians, sin

import numpy as np

from .behavior import EyeState

LID_R = 1.07
PUPIL_ANGLE = radians(13)  # mustan pisteen kulmasäde
IRIS_ANGLE = radians(0)  # 0 = ei iiristä (pelkkä musta piste kuten lelussa)

SCLERA = np.array([235, 238, 240], np.float32)  # BGR
PUPIL = np.array([20, 20, 20], np.float32)
IRIS = np.array([150, 110, 60], np.float32)
LID = np.array([120, 170, 225], np.float32)
BG_TOP = np.array([60, 50, 45], np.float32)
BG_BOTTOM = np.array([25, 22, 20], np.float32)

LIGHT = np.array([-0.4, 0.6, 0.7])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def sphere_t(origin, dirs, r, center=(0.0, 0.0, 0.0)):
    """Säteen ja pallon lähin etupuolen osuma: (osuiko, etäisyys t)."""
    o = origin - np.asarray(center)
    b = dirs @ o
    c = o @ o - r * r
    disc = b * b - c
    hit = disc > 0
    t = -b - np.sqrt(np.where(hit, disc, 0))
    return hit & (t > 0), t


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def shade(normal, view, spec_strength, shininess):
    """Lambert + Blinn-Phong samalla valolla kaikille pinnoille."""
    diffuse = np.clip(normal @ LIGHT, 0, 1)
    half = LIGHT + view
    half /= np.linalg.norm(half, axis=-1, keepdims=True)
    spec = np.clip(np.sum(normal * half, axis=-1), 0, 1) ** shininess
    return (
        (0.35 + 0.65 * diffuse)[..., None].astype(np.float32),
        (spec_strength * 255 * spec)[..., None].astype(np.float32),
    )


def gaze_matrix(yaw: float, pitch: float) -> np.ndarray:
    """Rotaatio, joka vie silmän paikallisen +z-akselin katsesuuntaan."""
    cy, sy, cp, sp = cos(yaw), sin(yaw), cos(-pitch), sin(-pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return ry @ rx


def view_rays(n: int, fov: float, distance: float, view_yaw: float, view_pitch: float, target=(0.0, 0.0, 0.0)):
    """Kameran sijainti ja säteiden suunnat (n x n x 3), kamera kiertää
    pistettä `target` etäisyydellä `distance`."""
    cam_dir = np.array(
        [sin(view_yaw) * cos(view_pitch), sin(view_pitch), cos(view_yaw) * cos(view_pitch)]
    )
    origin = np.asarray(target) + cam_dir * distance
    forward = -cam_dir
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    half = np.tan(fov / 2)
    s = np.linspace(-half, half, n)
    px, py = np.meshgrid(s, -s)
    dirs = forward + px[..., None] * right + py[..., None] * up
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return origin, dirs


def background(n: int):
    grad = np.linspace(0, 1, n, dtype=np.float32)[:, None, None]
    return (BG_TOP * (1 - grad) + BG_BOTTOM * grad) * np.ones((1, n, 1), np.float32)


class EyeLayer:
    """Yksi silmä luomineen tietystä kuvakulmasta.

    Valaistus ja osumat lasketaan kerran; `paint` piirtää pupillin ja luomet
    joka kuvalla. `occluder_t` on edessä olevan pinnan (esim. pään)
    etäisyys pikseleittäin: silmä näkyy vain siltä osin kuin se on edempänä.
    """

    def __init__(self, origin, dirs, center=(0.0, 0.0, 0.0), aa: float = radians(0.5), occluder_t=None):
        self.aa = aa
        center = np.asarray(center, np.float64)
        eye_hit, eye_t = sphere_t(origin, dirs, 1.0, center)
        lid_hit, lid_t = sphere_t(origin, dirs, LID_R, center)
        if occluder_t is not None:
            eye_hit &= eye_t < occluder_t
            lid_hit &= lid_t < occluder_t
        # Lasketaan vain silmän kattamalla alueella (naamassa silmä on pieni osa kuvaa).
        rows = np.flatnonzero((eye_hit | lid_hit).any(axis=1))
        cols = np.flatnonzero((eye_hit | lid_hit).any(axis=0))
        if rows.size == 0:
            rows = cols = np.array([0])
        self.region = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        eye_hit, lid_hit, eye_t, lid_t = (a[self.region] for a in (eye_hit, lid_hit, eye_t, lid_t))
        dirs = dirs[self.region]
        eye_p = origin - center + dirs * eye_t[..., None]
        lid_p = origin - center + dirs * lid_t[..., None]
        self.eye_hit, self.lid_hit = eye_hit, lid_hit
        self._eye_p = eye_p.astype(np.float32)
        # Luomikuoren elevaatiokulma x-akselin ympäri (0 = suoraan eteen).
        self._lid_phi = np.arctan2(lid_p[..., 1], lid_p[..., 2]).astype(np.float32)

        # Valaistus ei muutu kuvasta toiseen, joten valaistut värikerrokset
        # lasketaan tässä kerran. paint() vain sekoittaa niitä.
        view = -dirs
        eye_m = eye_hit[..., None]
        diffuse, spec = shade(eye_p / 1.0, view, 0.35, 60)
        self.sclera = (SCLERA * diffuse + spec).astype(np.float32)
        self._pupil_delta = ((PUPIL * diffuse + spec - self.sclera) * eye_m).astype(np.float32)
        self._iris_delta = ((IRIS * diffuse + spec - self.sclera) * eye_m).astype(np.float32)
        diffuse, spec = shade(lid_p / LID_R, view, 0.25, 20)
        self._lid_rgb = (LID * diffuse + spec).astype(np.float32)
        self._lid_rim = (0.45 * LID * diffuse).astype(np.float32)

    def paint_static(self, base) -> None:
        """Silmänvalkuainen pohjakuvaan (kerran)."""
        region = base[self.region]
        region[self.eye_hit] = self.sclera[self.eye_hit]

    def paint(self, full_img, state: EyeState) -> None:
        aa = self.aa
        img = full_img[self.region]  # näkymä, muutokset menevät koko kuvaan
        # Silmämuna: kulma pupillin akselista verrataan kosinina (ei arccos).
        cos_a = self._eye_p @ gaze_matrix(state.yaw, state.pitch).astype(np.float32)[:, 2]
        if IRIS_ANGLE > 0:
            k = _smoothstep(cos(IRIS_ANGLE + aa), cos(IRIS_ANGLE - aa), cos_a)
            img += k[..., None] * self._iris_delta
            pupil_delta = self._pupil_delta - self._iris_delta
        else:
            pupil_delta = self._pupil_delta
        k = _smoothstep(cos(PUPIL_ANGLE + aa), cos(PUPIL_ANGLE - aa), cos_a)
        img += k[..., None] * pupil_delta

        # Luomikuoret: peittävät, jos elevaatio on reunakulman ulkopuolella.
        phi = self._lid_phi
        cover_up = _smoothstep(state.upper_lid - aa, state.upper_lid + aa, phi)
        cover_lo = _smoothstep(state.lower_lid + aa, state.lower_lid - aa, phi)
        cover = np.maximum(cover_up, cover_lo) * self.lid_hit
        # Tumma reunaviiva antaa luomelle paksuuden tunnun.
        edge_w = radians(2.5)
        rim = np.maximum(
            _smoothstep(state.upper_lid + edge_w, state.upper_lid, phi) * cover_up,
            _smoothstep(state.lower_lid - edge_w, state.lower_lid, phi) * cover_lo,
        )
        lid = self._lid_rgb - rim[..., None] * self._lid_rim
        img += cover[..., None] * (lid - img)


class EyeRenderer:
    def __init__(self, size: int = 400, distance: float = 6.0, fov_deg: float = 30.0):
        self.size = size
        self.distance = distance
        self.fov = radians(fov_deg)
        self.set_view(0.0, 0.0)

    def set_view(self, view_yaw: float, view_pitch: float) -> None:
        """Katselukulma (kameran kierto silmän ympäri) testausta varten."""
        n = self.size
        origin, dirs = view_rays(n, self.fov, self.distance, view_yaw, view_pitch)
        # Reunojen pehmennys noin yhden pikselin levyiseksi (kulmana pallon
        # pinnalla), jotta reunat ovat terävät kuvan koosta riippumatta.
        aa = 2 * np.tan(self.fov / 2) * self.distance / n
        self._eye = EyeLayer(origin, dirs, aa=aa)
        self._base = background(n)
        self._eye.paint_static(self._base)

    def render(self, state: EyeState) -> np.ndarray:
        img = self._base.copy()
        self._eye.paint(img, state)
        return np.clip(img, 0, 255).astype(np.uint8)
