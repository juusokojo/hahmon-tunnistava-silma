"""Käynnistys: python -m silma [--camera N | --video tiedosto | --demo] [--record out.mp4]

Ilman --camera-valintaa ohjelma listaa kamerat ja kysyy, mitä käytetään.
Silmä avautuu koko ruudun kokoisena; --window näyttää vanhan ikkunanäkymän.

Näppäimet:
  a/d, w/s  kierrä katselukulmaa     r  palauta näkymä
  b         räpäytä                   q / Esc  lopeta
  f         koko ruutu / ikkuna       h  piilota / näytä kamerakuva
  c         kalibroi: "katso suoraan minuun tästä kohdasta"
  x         poista kalibrointi
"""

import argparse
import time
from math import cos, exp, radians, sin

import cv2
import numpy as np

from .behavior import EyeController
from .calibration import NONE, apply_calibration, calibration_point, load_calibration, save_calibration
from .config import EyeConfig
from .display import FULLSCREEN_FOV_DEG, compose_fullscreen, open_window, set_fullscreen, window_size
from .renderer import EyeRenderer
from .tracking import MODE_FACING, MODE_PERSON, Tracker


WINDOW_SIZE = (960, 600)  # ikkunan koko, kun ei olla koko ruudun tilassa


class SyntheticTarget:
    """Testikohde ilman kameraa: kasvot liikkuvat ja välillä katoavat."""

    def __init__(self):
        self.t = 0.0
        self.distance = 1.0

    def update(self, dt):
        self.t += dt
        t = self.t
        self.distance = 0.9 + 0.6 * sin(t * 0.3)  # 0,3–1,5 m (näkyy naaman silmien kääntymisenä)
        if 6.0 < t % 14.0 < 9.0:
            return None  # kasvot poissa näkyvistä -> silmä vilkuilee
        yaw = radians(25) * sin(t * 0.7) + (radians(10) if int(t / 3) % 2 else 0)
        pitch = radians(10) * sin(t * 1.3) * cos(t * 0.4)
        return yaw, pitch


class SingleEye:
    """Näkymä, jossa on yksi silmä. Naama (python -m naama) käyttää samaa
    sovellusta omalla näkymällään, jossa on pää ja kaksi silmää."""

    def __init__(self, size: int, big_layout: bool):
        # Koko ruudulla silmä zoomataan täyttämään ruudun korkeus.
        self.renderer = EyeRenderer(size, fov_deg=FULLSCREEN_FOV_DEG if big_layout else 30.0)

    def set_view(self, view_yaw: float, view_pitch: float) -> None:
        self.scene.set_view(view_yaw, view_pitch)

    def render(self, state, distance: float):
        return self.renderer.render(state)


def _overlay(img, lines):
    for i, text in enumerate(lines):
        cv2.putText(img, text, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def main(make_scene=SingleEye, title: str = "silma", description: str = "Kasvoja seuraava silmä – simulaattori"):
    """`make_scene(koko, big_layout)` palauttaa näkymän, jolla on
    set_view(yaw, pitch) ja render(tila, etäisyys_m) -> neliökuva."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--camera", type=int, help="kameran numero (ohittaa valintavalikon)")
    ap.add_argument("--video", help="videotiedosto kameran sijaan")
    ap.add_argument("--demo", action="store_true", help="synteettinen kohde, ei kameraa")
    ap.add_argument("--mirrored", action="store_true", help="kamerakuva on peilattu")
    ap.add_argument("--headless", action="store_true", help="ei ikkunaa (käytä --record)")
    ap.add_argument("--record", help="tallenna video (mp4)")
    ap.add_argument("--seconds", type=float, default=0, help="lopeta N sekunnin jälkeen")
    ap.add_argument("--window", action="store_true", help="ikkuna koko ruudun sijaan")
    ap.add_argument("--size", type=int, help="silmän laskentatarkkuus pikseleinä (oletus 400, koko ruutu 720)")
    ap.add_argument("--no-person", action="store_true", help="vain kasvontunnistus, ei hahmoja")
    ap.add_argument("--servos", action="store_true", help="ohjaa myös PCA9685-servoja")
    args = ap.parse_args()

    cfg = EyeConfig()
    if args.camera is not None:
        cfg.camera.index = args.camera
    elif not (args.demo or args.video):
        from .camera_select import choose_camera

        cfg.camera.index = choose_camera()
    cfg.camera.mirrored = args.mirrored
    cfg.person.enabled = not args.no_person
    controller = EyeController(cfg)
    # Näytöllä silmä täyttää ikkunan (koko ruutu tai tavallinen ikkuna) ja
    # mukautuu sen kokoon. Tallenne tarvitsee kiinteän kuvakoon, joten se
    # käyttää vanhaa asettelua: kamerakuva ja silmä vierekkäin.
    big_layout = not (args.headless or args.record)
    fullscreen = big_layout and not args.window
    size = args.size or (720 if big_layout else 400)
    scene = make_scene(size, big_layout)
    panel = 400
    servo_out = None
    if args.servos:
        from .servos import ServoOutput

        servo_out = ServoOutput()

    cap = tracker = synthetic = None
    if args.demo:
        synthetic = SyntheticTarget()
    else:
        cap = cv2.VideoCapture(args.video if args.video else cfg.camera.index)
        if not args.video:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera.height)
        if not cap.isOpened():
            raise SystemExit("Kameraa/videota ei saatu auki. Kokeile --demo.")
        tracker = Tracker(cfg)

    # Videolla ja demossa käytetään tasaista aika-askelta, jotta tallenne
    # vastaa reaaliaikaa riippumatta laskentanopeudesta.
    fixed_dt = None
    if args.demo:
        fixed_dt = 1 / 30
    elif args.video:
        fixed_dt = 1 / (cap.get(cv2.CAP_PROP_FPS) or 30)

    writer = None
    view_yaw = view_pitch = 0.0
    sim_t = 0.0
    # Kalibrointi koskee vain livekameraa (ei demoa eikä videotiedostoja).
    live = not (synthetic or args.video)
    calibration = load_calibration() if live else NONE
    raw_target = None  # viimeisin kohde ennen kalibrointia (face_tracker.Target)
    if live and not args.headless:
        print("Vinkki: jos silmä katsoo ohitsesi, istu normaalisti, katso silmää ja paina c.")
    last = time.monotonic()
    fps = 0.0
    show_camera = True
    # Katsojan etäisyys (m), tasoitettuna. Kaksisilmäinen naama kääntää
    # silmiä sen mukaan hieman sisäänpäin; kun ketään ei näy, arvo säilyy.
    distance = 1.0
    if not args.headless:
        open_window(fullscreen, WINDOW_SIZE, title)

    while True:
        now = time.monotonic()
        dt = fixed_dt or min(now - last, 0.1)
        if not fixed_dt:
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
        last = now
        sim_t += dt

        cam_view = None
        raw_target = None
        if synthetic:
            target = synthetic.update(dt)
            distance = synthetic.distance
        else:
            ok, frame = cap.read()
            if not ok:
                break
            found = tracker.update(frame)
            if found is not None:
                tgt = raw_target = found.target
                # Vihreä = katsoo kameraan, keltainen = kasvot sivulta, oranssi = hahmo.
                color = {MODE_FACING: (0, 255, 0), MODE_PERSON: (0, 140, 255)}.get(found.mode, (0, 220, 255))
                x, y, bw, bh = (int(v) for v in found.box)
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
                cv2.circle(frame, tuple(int(v) for v in found.point), 4, (0, 0, 255), -1)
                _overlay(frame, [found.mode, f"etaisyys ~{tgt.position_m[2]:.1f} m"])
            cam_view = frame
            target = apply_calibration(raw_target, calibration)
            if raw_target is not None:
                distance += (raw_target.position_m[2] - distance) * (1 - exp(-4.0 * dt))

        state = controller.update(target, dt)
        if servo_out:
            servo_out.apply(state)
        eye = scene.render(state, distance)
        info = (
            [
                f"yaw {np.degrees(state.yaw):+5.1f}  pitch {np.degrees(state.pitch):+5.1f}",
                f"luomi {state.lid_open:.2f}  {'seuraa' if state.tracking else 'etsii'}",
            ]
            + (["kalibroitu (x poistaa)"] if calibration != NONE else [])
            + ([f"{fps:4.1f} fps"] if not fixed_dt else [])
        )

        if big_layout:
            out = compose_fullscreen(eye, cam_view, info, window_size(WINDOW_SIZE, title), show_camera)
        else:
            side = cv2.resize(eye, (panel, panel)) if eye.shape[0] != panel else eye.copy()
            _overlay(side, info)
            out = side
            if cam_view is not None and show_camera:
                cam_small = cv2.resize(cam_view, (int(cam_view.shape[1] * panel / cam_view.shape[0]), panel))
                out = np.hstack([cam_small, side])

        if args.record:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.record, fourcc, 1 / (fixed_dt or 1 / 30), (out.shape[1], out.shape[0]))
            writer.write(out)

        if not args.headless:
            cv2.imshow(title, out)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            step = radians(10)
            moves = {ord("a"): (-step, 0), ord("d"): (step, 0), ord("w"): (0, step), ord("s"): (0, -step)}
            if key in moves:
                view_yaw += moves[key][0]
                view_pitch = max(-1.2, min(1.2, view_pitch + moves[key][1]))
                scene.set_view(view_yaw, view_pitch)
            elif key == ord("r"):
                view_yaw = view_pitch = 0.0
                scene.set_view(0, 0)
            elif key == ord("f") and big_layout:
                fullscreen = not fullscreen
                set_fullscreen(fullscreen, title)
            elif key == ord("h"):
                show_camera = not show_camera
            elif key == ord("b"):
                controller.blink.trigger()
            elif key == ord("c") and raw_target is not None and live:
                calibration = calibration_point(raw_target)
                save_calibration(calibration)
            elif key == ord("x") and live:
                calibration = NONE
                save_calibration(calibration)

        if args.seconds and sim_t >= args.seconds:
            break

    if writer:
        writer.release()
    if cap:
        cap.release()
    cv2.destroyAllWindows() if not args.headless else None


if __name__ == "__main__":
    main()
