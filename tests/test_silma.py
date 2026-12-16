from math import atan2, degrees, radians

import numpy as np
import pytest

from silma.behavior import EyeController, EyeState, lid_angles
from silma.config import CameraConfig, DetectorConfig, EyeConfig, LidConfig
from silma.face_tracker import Face, FaceDetector, face_to_target
from silma.renderer import EyeRenderer
from silma.servos import ServoLayout, servo_angles


def _face_at(u, v, iod_px=60):
    return Face(box=(u - 50, v - 60, 100, 120), eyes_mid=(u, v), interocular_px=iod_px, score=0.9)


def test_centered_face_corrects_camera_parallax():
    cam = CameraConfig(offset_m=(0.0, 0.05, 0.0))
    t = face_to_target(_face_at(320, 240), (640, 480), cam, 0.063)
    z = t.position_m[2]
    assert t.yaw == pytest.approx(0.0, abs=1e-9)
    # Kamera on silmän yläpuolella -> silmän pitää katsoa hieman ylös.
    assert t.pitch == pytest.approx(atan2(0.05, z), rel=1e-6)


def test_face_on_image_right_turns_eye_toward_negative_x():
    cam = CameraConfig()
    t = face_to_target(_face_at(600, 240), (640, 480), cam, 0.063)
    assert t.yaw < 0
    cam.mirrored = True
    assert face_to_target(_face_at(600, 240), (640, 480), cam, 0.063).yaw > 0


def test_closer_face_gives_shorter_distance():
    cam = CameraConfig()
    near = face_to_target(_face_at(320, 240, 120), (640, 480), cam, 0.063)
    far = face_to_target(_face_at(320, 240, 40), (640, 480), cam, 0.063)
    assert near.position_m[2] < far.position_m[2]


def _blink_starts(states):
    lids = np.array([s.lid_open for s in states])
    return np.sum((lids[1:] < 0.5) & (lids[:-1] >= 0.5))


def test_blink_rate_is_human_like():
    ctrl = EyeController(EyeConfig(), seed=1)
    dt = 1 / 60
    states = [ctrl.update((0.0, 0.0), dt) for _ in range(int(600 / dt))]
    per_min = _blink_starts(states) / 10
    assert 12 <= per_min <= 25


def test_gaze_reaches_target_and_respects_limits():
    cfg = EyeConfig()
    ctrl = EyeController(cfg, seed=2)
    for _ in range(60):
        s = ctrl.update((radians(20), radians(-10)), 1 / 60)
    assert degrees(s.yaw) == pytest.approx(20, abs=1.0)
    assert degrees(s.pitch) == pytest.approx(-10, abs=1.0)
    for _ in range(60):
        s = ctrl.update((radians(80), 0.0), 1 / 60)
    assert s.yaw <= cfg.gaze.max_yaw + radians(1)


def test_saccade_is_fast():
    ctrl = EyeController(EyeConfig(), seed=3)
    ctrl.update((0.0, 0.0), 1 / 60)
    t = 0.0
    while abs(degrees(ctrl.update((radians(20), 0.0), 1 / 240).yaw) - 20) > 1.0:
        t += 1 / 240
        assert t < 0.2


def test_lost_face_makes_eye_wander():
    ctrl = EyeController(EyeConfig(), seed=4)
    for _ in range(30):
        ctrl.update((0.0, 0.0), 1 / 30)
    yaws = [ctrl.update(None, 1 / 30).yaw for _ in range(300)]
    assert np.ptp(yaws) > radians(3)


def _pupil_centroid_x(img):
    n = img.shape[0]
    yy, xx = np.mgrid[:n, :n]
    on_ball = (xx - n / 2) ** 2 + (yy - n / 2) ** 2 < (0.25 * n) ** 2
    dark = (img.max(axis=2) < 60) & on_ball
    return np.nonzero(dark)[1].mean()


def test_renderer_pupil_follows_yaw_and_lids_close():
    r = EyeRenderer(200)
    up, lo = lid_angles(LidConfig(), 1.0, 0.0)
    center = _pupil_centroid_x(r.render(EyeState(upper_lid=up, lower_lid=lo)))
    right = _pupil_centroid_x(r.render(EyeState(yaw=radians(25), upper_lid=up, lower_lid=lo)))
    assert right > center + 10

    up, lo = lid_angles(LidConfig(), 0.0, 0.0)
    closed = r.render(EyeState(upper_lid=up, lower_lid=lo, lid_open=0.0))
    assert np.sum(closed.min(axis=2) > 200) < 50  # ei valkoista näkyvissä


def test_servo_mapping_clamps():
    layout = ServoLayout()
    a = servo_angles(EyeState(yaw=radians(200)), layout)
    assert a[layout.yaw.channel] == layout.yaw.max_deg


def test_detector_runs_on_empty_frame():
    det = FaceDetector(DetectorConfig())
    assert det.detect(np.zeros((480, 640, 3), np.uint8)) == []


def test_camera_choice_parsing():
    from silma.camera_select import parse_choice

    assert parse_choice("", [0, 1, 2], 1) == 1
    assert parse_choice(" 2 ", [0, 1, 2], 0) == 2
    assert parse_choice("5", [0, 1, 2], 0) is None
    assert parse_choice("abc", [0, 1, 2], 0) is None


def test_macos_camera_names_parsing():
    from silma.camera_select import parse_macos_camera_names

    text = '{"SPCameraDataType": [{"_name": "FaceTime HD Camera"}, {"_name": "Logitech BRIO"}]}'
    assert parse_macos_camera_names(text) == {0: "FaceTime HD Camera", 1: "Logitech BRIO"}
    assert parse_macos_camera_names("not json") == {}


# --- Kohteen valinta: kasvot ensin, sitten hahmot ---------------------------

from silma.face_tracker import facing_camera
from silma.person_detector import Person
from silma.tracking import MODE_FACE, MODE_FACING, MODE_PERSON, Detection, Tracker, person_distance, pick


def test_facing_camera_uses_nose_position():
    front = Face(box=(0, 0, 100, 100), eyes_mid=(50, 40), interocular_px=40, score=0.9, nose=(51, 55))
    side = Face(box=(0, 0, 100, 100), eyes_mid=(50, 40), interocular_px=40, score=0.9, nose=(72, 55))
    assert facing_camera(front, 0.3)
    assert not facing_camera(side, 0.3)


def _det(box):
    return Detection(MODE_PERSON, box, (0, 0), None)


def test_pick_sticks_to_current_target_but_much_closer_one_takes_over():
    a, b = (100, 100, 50, 100), (400, 100, 60, 110)
    assert pick([a, b], _det(a), lambda x: x) == a  # b vain vähän isompi
    near = (400, 50, 150, 300)
    assert pick([a, near], _det(a), lambda x: x) == near
    assert pick([a, b], None, lambda x: x) == b  # ei edellistä -> suurin


def test_person_distance_uses_height_or_width():
    f = 500.0
    full = person_distance((100, 50, 60, 340), (640, 480), f, 1.7, 0.5)
    assert full == pytest.approx(f * 1.7 / 340)
    cropped = person_distance((100, 0, 200, 480), (640, 480), f, 1.7, 0.5)
    assert cropped == pytest.approx(f * 0.5 / 200)


class _Fake:
    def __init__(self, items):
        self.items = items

    def detect(self, frame):
        return self.items


def _tracker(faces, people):
    t = Tracker(EyeConfig())
    t.faces, t.people = _Fake(faces), _Fake(people)
    return t


FRAME = np.zeros((480, 640, 3), np.uint8)
FACING = Face(box=(100, 100, 80, 100), eyes_mid=(140, 140), interocular_px=30, score=0.9, nose=(141, 160))
SIDE = Face(box=(400, 100, 120, 140), eyes_mid=(460, 140), interocular_px=40, score=0.9, nose=(480, 160))
PERSON = Person(box=(300, 50, 100, 380), score=0.8)


def test_tracker_priority_facing_face_then_any_face_then_person():
    assert _tracker([SIDE, FACING], [PERSON]).update(FRAME).mode == MODE_FACING
    assert _tracker([SIDE], [PERSON]).update(FRAME).mode == MODE_FACE
    found = _tracker([], [PERSON]).update(FRAME)
    assert found.mode == MODE_PERSON
    assert found.point[1] < 50 + 380 * 0.2  # katse pään korkeudelle
    assert _tracker([], []).update(FRAME) is None


def _target_at(x, y, z):
    from silma.face_tracker import Target

    return Target(position_m=(x, y, z), yaw=atan2(x, z), pitch=atan2(y, z))


def test_calibration_holds_when_viewer_moves_further_away():
    from silma.calibration import apply_calibration, calibration_point

    # Katsoja 0,6 m päässä, 10 cm silmän yläpuolella -> kalibroidaan.
    near = _target_at(0.0, 0.10, 0.6)
    cal = calibration_point(near)
    assert apply_calibration(near, cal) == pytest.approx((0.0, 0.0))
    # Peruuttaa samalla korkeudella 2 metriin: silmä katsoo yhä suoraan häneen
    # (kiinteä kulmakorjaus olisi kääntänyt katseen ~10° alas, ohi).
    far = _target_at(0.0, 0.10, 2.0)
    assert apply_calibration(far, cal) == pytest.approx((0.0, 0.0))
    # Sama 30 cm sivuttaisliike: kulma loivenee etäisyyden kasvaessa.
    yaw_near = apply_calibration(_target_at(0.3, 0.10, 0.6), cal)[0]
    yaw_far = apply_calibration(_target_at(0.3, 0.10, 2.0), cal)[0]
    assert degrees(yaw_near) == pytest.approx(26.6, abs=0.1)
    assert degrees(yaw_far) == pytest.approx(8.5, abs=0.1)


def test_calibration_persists_and_ignores_old_angle_format(tmp_path):
    from silma.calibration import NONE, load_calibration, save_calibration

    f = tmp_path / "kal.json"
    assert load_calibration(f) == NONE  # ei tiedostoa -> ei kalibrointia
    save_calibration((0.02, 0.1), f)
    assert load_calibration(f) == pytest.approx((0.02, 0.1))
    f.write_text('{"yaw": 0.1, "pitch": 0.2}')  # vanha kulmamuoto
    assert load_calibration(f) == NONE


def test_fullscreen_layout_eye_fills_height_and_camera_in_corner():
    from silma.display import FULLSCREEN_FOV_DEG, INSET_FRACTION, MARGIN, compose_fullscreen

    eye = EyeRenderer(120, fov_deg=FULLSCREEN_FOV_DEG).render(EyeState())
    camera = np.full((480, 640, 3), (0, 0, 255), np.uint8)  # punainen
    out = compose_fullscreen(eye, camera, ["info"], (1600, 900))
    assert out.shape == (900, 1600, 3)
    # Kamerakuva vasemmassa yläkulmassa, noin viidesosa ruudun leveydestä.
    inset_w = int(1600 * INSET_FRACTION)
    assert (out[MARGIN + 10, MARGIN + 10] == (0, 0, 255)).all()
    assert not (out[MARGIN + 10, MARGIN + inset_w + 10] == (0, 0, 255)).all()
    # Silmä keskellä: ruudun keskipiste on valkoista silmämunaa tai pupillia,
    # ei taustaa, ja silmä ulottuu lähes koko korkeudelle.
    center_col = out[:, 800].astype(int)
    not_bg = np.abs(center_col - out[:, 5].astype(int)).sum(axis=1) > 30
    assert not_bg.sum() > 0.7 * 900

    hidden = compose_fullscreen(eye, camera, ["info"], (1600, 900), show_camera=False)
    assert not (hidden[MARGIN + 10, MARGIN + 10] == (0, 0, 255)).all()
