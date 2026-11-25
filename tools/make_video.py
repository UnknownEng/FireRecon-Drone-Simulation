"""Edits a recorded mission (tools/record_mission.py) into an MP4 (H.264, 1280x720, 30 fps).

    .venv\\Scripts\\python.exe tools\\make_video.py recordings\\<session>
"""
from __future__ import annotations

import bisect
import glob
import json
import math
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.geo import haversine_m  # noqa: E402
from common.geodata import Mosaic, ll_to_px  # noqa: E402

W, H, FPS = 1280, 720, 30
FONTS = Path(r"C:\Windows\Fonts")


def font(name, size):
    try:
        return ImageFont.truetype(str(FONTS / name), size)
    except OSError:
        return ImageFont.load_default()


F = {k: font(*v) for k, v in {
    "brand": ("segoeuib.ttf", 14), "phase": ("bahnschrift.ttf", 34), "sub": ("segoeui.ttf", 17),
    "cam": ("segoeuib.ttf", 12), "tele_k": ("segoeui.ttf", 12), "tele_v": ("bahnschrift.ttf", 22),
    "card_t": ("segoeuib.ttf", 14), "card": ("segoeui.ttf", 15), "card_v": ("bahnschrift.ttf", 17),
    "toast": ("bahnschrift.ttf", 24), "small": ("segoeui.ttf", 11), "speed": ("bahnschrift.ttf", 18),
    "title": ("bahnschrift.ttf", 54), "title2": ("segoeui.ttf", 22), "h2": ("bahnschrift.ttf", 30),
    "mono": ("consola.ttf", 15)}.items()}
ORANGE, WHITE, GREY, CYAN, RED, YELLOW = (255, 140, 40), (240, 240, 240), (165, 172, 182), (60, 210, 255), (255, 60, 50), (255, 214, 0)

PHASES = {
    "PREFLIGHT": ("Pre-flight checks", "GPS lock · EKF alignment · RPi5 sets mission parameters"),
    "TAKEOFF": ("Take-off", "GUIDED mode · arm · climb to 30 m"),
    "TRANSIT": ("Transit to reported fire", "Thermal camera scanning ahead (gimbal -30°)"),
    "DETECTED": ("Fire detected", "Thermal hot-spot geolocated -> re-targeting onto the real fire"),
    "SURVEY": ("Thermal survey orbit", "Mapping the perimeter in GPS · measuring rate of spread"),
    "RTL": ("Return to launch", "ArduPilot RTL · RPi5 finalising the analysis"),
    "LANDING": ("Landing", "Auto-land at the take-off point"),
    "LANDED": ("Landed - mission complete", "Report saved on the Pi's SD card · shown on the phone"),
}
CAMS = {"pad": "ORBIT CAM", "chase": "CHASE CAM", "wide": "WIDE SHOT", "fpv": "PI CAMERA 3 VIEW (simulated)",
        "cine": "CINEMATIC VIEW", "top": "OVERHEAD VIEW", "fire": "FIRE VIEW"}
ATTRIB = ("Imagery © Esri, Maxar · Terrain: AWS Terrain Tiles · Buildings © OpenStreetMap contributors · "
          "CesiumJS · simulated fire")


def rrect(d, box, r, fill, outline=None, width=1):
    d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


def text(d, xy, s, f, fill=WHITE, anchor="la", shadow=True):
    if shadow:
        d.text((xy[0] + 1, xy[1] + 1), s, font=f, fill=(0, 0, 0, 170), anchor=anchor)
    d.text(xy, s, font=f, fill=fill, anchor=anchor)


def fmt(v, d=0, unit=""):
    if v is None:
        return "—"
    return f"{v:,.{d}f}{unit}"


class Session:
    def __init__(self, d: Path):
        self.d = d
        self.frames = sorted((int(p.stem.split("_")[0]) / 1000.0, p.stem.split("_")[1], p)
                             for p in (d / "frames").glob("*.jpg"))
        self.ft = [f[0] for f in self.frames]
        self.tele = [json.loads(l) for l in open(d / "telemetry.jsonl") if l.strip()]
        self.tt = [x["t"] for x in self.tele]
        self.vtx = sorted((int(p.stem) / 1000.0, p) for p in (d / "vtx").glob("*.jpg"))
        self.vt = [v[0] for v in self.vtx]
        t0 = self.tele[0]["t"]
        reps = [Path(p) for p in glob.glob(str(ROOT / "missions" / "*" / "report.json"))
                if Path(p).stat().st_mtime > t0]
        self.report = json.loads(sorted(reps)[-1].read_text()) if reps else None
        self.mission_dir = sorted(reps)[-1].parent if reps else None
        # key events
        self.ev = {}
        lap = 0
        self.laps = []
        for x in self.tele:
            p = x["phase"]
            for key in ("TAKEOFF", "TRANSIT", "SURVEY", "RTL", "LANDING", "LANDED"):
                if p == key and key not in self.ev:
                    self.ev[key] = x["t"]
            if x.get("detection") and "DETECTED" not in self.ev:
                self.ev["DETECTED"] = x["t"]
                self.det = x["detection"]
            for line in x.get("log") or []:
                if "orbit lap" in line:
                    n = int(line.split("orbit lap ")[1].split("/")[0])
                    if n > lap:
                        lap = n
                        self.laps.append((x["t"], n))
        self.home = None
        for x in self.tele:
            v = x["vehicle"]
            if v.get("connected") and v.get("lat"):
                self.home = (v["lat"], v["lon"])
                break
        self._cache = {}

    def tele_at(self, t):
        i = max(0, min(len(self.tt) - 1, bisect.bisect_right(self.tt, t) - 1))
        return self.tele[i]

    def frame_at(self, t):
        i = bisect.bisect_left(self.ft, t)
        if 0 < i < len(self.ft):
            a, b = i - 1, i
            gap = self.ft[b] - self.ft[a]
            if self.frames[a][1] == self.frames[b][1] and 0 < gap < 0.7:
                w = (t - self.ft[a]) / gap
                fa, fb = self._load(a), self._load(b)
                if w < 0.08:
                    return fa
                if w > 0.92:
                    return fb
                return cv2.addWeighted(fa, 1 - w, fb, w, 0)
        cands = [j for j in (i - 1, i) if 0 <= j < len(self.ft)]
        j = min(cands, key=lambda k: abs(self.ft[k] - t))
        return self._load(j)

    def _load(self, j):
        p = self.frames[j][2]
        if p not in self._cache:
            if len(self._cache) > 40:
                self._cache.clear()
            img = cv2.imread(str(p))
            if img is None:
                img = np.zeros((H, W, 3), np.uint8)
            if img.shape[:2] != (H, W):  # Pi-cam view is 4:3 -> letterbox
                s = min(W / img.shape[1], H / img.shape[0])
                r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
                canvas = np.zeros((H, W, 3), np.uint8)
                y0, x0 = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
                canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
                img = canvas
            self._cache[p] = img
        return self._cache[p]

    def vtx_at(self, t):
        if not self.vtx:
            return None
        i = max(0, min(len(self.vt) - 1, bisect.bisect_right(self.vt, t) - 1))
        return self.vtx[i][1]


# ---------------------------------------------------------------------- timeline
def speed_fn(S: Session):
    ev = S.ev
    det = ev.get("DETECTED")
    landed = ev.get("LANDED", S.tt[-1])

    def sp(t):
        if det and det - 2 <= t <= det + 10:
            return 1.5
        if t >= landed:
            return 1.5
        if t >= landed - 14:
            return 2.0
        p = S.tele_at(t)["phase"]
        return {"TAKEOFF": 2.0, "TRANSIT": 3.0, "SURVEY": 6.0, "RTL": 6.0, "LANDING": 3.0}.get(p, 1.5)
    return sp


# ---------------------------------------------------------------------- overlays
def overlay(S: Session, t, speed, vtx_cache):
    x = S.tele_at(t)
    v, st, phase = x["vehicle"], x.get("stats"), x["phase"]
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    # brand + phase
    rrect(d, (16, 14, 470, 40), 8, (10, 12, 16, 170))
    text(d, (28, 19), "FIRE-RECON UAV  ·  ArduPilot SITL (H743)  +  Raspberry Pi 5", F["brand"], ORANGE, shadow=False)
    key = phase
    if phase == "TRANSIT" and "DETECTED" in S.ev and t >= S.ev["DETECTED"]:
        key = "DETECTED"
    if phase in ("REPORT", "COMPLETE"):
        key = "LANDED"
    title, sub = PHASES.get(key, (phase or "Booting", ""))
    if key == "SURVEY":
        n = sum(1 for lt, _ in S.laps if lt <= t)
        sub = f"Mapping the perimeter in GPS · measuring rate of spread · lap {min(n + 1, 3)}/3"
    text(d, (24, 50), title.upper(), F["phase"], WHITE)
    text(d, (26, 92), sub, F["sub"], (225, 228, 232))
    # label by the frame actually shown (telemetry's view name can lag the picture by a moment)
    i = max(0, min(len(S.ft) - 1, bisect.bisect_left(S.ft, t)))
    src_fpv = S.frames[i][1] == "fpv"
    view = "fpv" if src_fpv else (x.get("view") if x.get("view") != "fpv" else "chase")
    cam = CAMS.get(view or "", "")
    if cam:
        rrect(d, (24, 122, 34 + d.textlength(cam, font=F["cam"]) + 12, 142), 6, (255, 140, 40, 210))
        text(d, (30, 125), cam, F["cam"], (20, 20, 20), shadow=False)

    # speed chip
    if speed > 1.05:
        s = f"{speed:g}× SPEED"
        w = d.textlength(s, font=F["speed"])
        rrect(d, (W / 2 - w / 2 - 14, 14, W / 2 + w / 2 + 14, 44), 15, (0, 0, 0, 150))
        text(d, (W / 2, 29), s, F["speed"], WHITE, anchor="mm", shadow=False)

    # telemetry card (top right)
    x0 = W - 300
    rrect(d, (x0, 14, W - 16, 132), 10, (10, 12, 16, 175))
    tplus = t - S.ev.get("TAKEOFF", t)
    dist = haversine_m(S.home[0], S.home[1], v["lat"], v["lon"]) if S.home and v.get("lat") else 0
    items = [("MODE", (v.get("mode") or "--").replace("Mode(0x00000000)", "--")), ("ALT AGL", f"{v.get('rel_alt', 0):.0f} m"),
             ("SPEED", f"{v.get('gs', 0):.1f} m/s"), ("BATTERY", f"{v.get('batt_pct', 0)} %"),
             ("FROM HOME", f"{dist:.0f} m"), ("T+", f"{int(max(0, tplus)) // 60:02d}:{int(max(0, tplus)) % 60:02d}")]
    for i, (k, val) in enumerate(items):
        cx, cy = x0 + 14 + (i % 3) * 92, 22 + (i // 3) * 54
        text(d, (cx, cy), k, F["tele_k"], GREY, shadow=False)
        col = WHITE
        if k == "BATTERY":
            b = v.get("batt_pct", 100)
            col = (90, 220, 120) if b > 50 else (255, 210, 60) if b > 30 else RED
        text(d, (cx, cy + 15), val, F["tele_v"], col, shadow=False)

    # analysis card (bottom left)
    if st and phase not in ("TAKEOFF",):
        tr = x.get("truth") or {}
        rows = [("Burned area", fmt(st.get("area_m2"), 0, " m²"), fmt(tr.get("area_m2"), 0)),
                ("Perimeter", fmt(st.get("perimeter_m"), 0, " m"), ""),
                ("Spread rate", fmt(st.get("head_ros_m_per_min"), 1, " m/min") if st.get("head_ros_m_per_min") is not None else "measuring…",
                 fmt(tr.get("head_ros_m_per_min"), 1)),
                ("Spread toward", f"{st['spread_dir_deg']:.0f}° {st['spread_dir']}" if st.get("spread_dir_deg") is not None else "—",
                 fmt(tr.get("spread_direction_deg"), 0, "°")),
                ("Max temp", fmt(st.get("max_temp_c"), 0, " °C") + ("+" if st.get("sensor_saturated") else ""), ""),
                ("Hotspots", str(len(st.get("hotspots") or [])), ""),
                ("Centroid", f"{st['centroid'][0]:.5f}, {st['centroid'][1]:.5f}", "")]
        y0 = H - 40 - 26 * len(rows) - 36
        rrect(d, (16, y0, 400, H - 34), 10, (10, 12, 16, 180))
        text(d, (30, y0 + 10), "RPi5 FIRE ANALYSIS", F["card_t"], ORANGE, shadow=False)
        text(d, (388, y0 + 12), "sim truth", F["small"], GREY, anchor="ra", shadow=False)
        for i, (k, m, tv) in enumerate(rows):
            yy = y0 + 36 + 26 * i
            text(d, (30, yy), k, F["card"], GREY, shadow=False)
            text(d, (300, yy - 1), m, F["card_v"], (255, 210, 120), anchor="ra", shadow=False)
            if tv and tv != "—":
                text(d, (388, yy + 2), tv, F["small"], (130, 200, 255), anchor="ra", shadow=False)

    # VTX picture-in-picture (bottom right)
    vp = S.vtx_at(t)
    if vp is not None and phase not in (None, "BOOT", "CONNECT"):
        if vp not in vtx_cache:
            vtx_cache.clear()
            im = Image.open(vp).convert("RGB").resize((384, 288), Image.LANCZOS)
            vtx_cache[vp] = im
        im = vtx_cache[vp]
        bx, by = W - 16 - 384, H - 34 - 288
        rrect(d, (bx - 6, by - 26, W - 10, H - 28), 10, (10, 12, 16, 190))
        text(d, (bx, by - 22), "LIVE VTX FEED -> PHONE  (RPi5 OSD + thermal)", F["cam"], ORANGE, shadow=False)
        layer.paste(im.convert("RGBA"), (bx, by))

    # event toasts
    toasts = []
    if "TAKEOFF" in S.ev:
        toasts.append((S.ev["TAKEOFF"], "MOTORS ARMED - TAKE-OFF", WHITE))
    if "DETECTED" in S.ev:
        dd = S.det
        toasts.append((S.ev["DETECTED"], f"FIRE DETECTED  {dd['lat']:.5f} N, {dd['lon']:.5f} E  ·  {dd['max_temp_c']:.0f} °C", (255, 120, 60)))
    for lt, n in S.laps:
        msg = "FULL FIRE MAPPED - measuring spread rate" if n == 1 else f"ORBIT {n}/3 COMPLETE"
        toasts.append((lt, msg, YELLOW))
    if "RTL" in S.ev:
        toasts.append((S.ev["RTL"], "SURVEY COMPLETE - RETURNING HOME", CYAN))
    if "LANDED" in S.ev:
        toasts.append((S.ev["LANDED"], "TOUCHDOWN - REPORT GENERATED", (90, 220, 120)))
    for et, msg, col in toasts:
        age = (t - et) / max(speed, 1)  # seconds of video since the event
        if 0 <= age < 3.5:
            a = min(1, age * 4, (3.5 - age) * 2)
            w = d.textlength(msg, font=F["toast"])
            rrect(d, (W / 2 - w / 2 - 22, 160, W / 2 + w / 2 + 22, 204), 10, (10, 12, 16, int(200 * a)), outline=col + (int(255 * a),), width=2)
            d.text((W / 2, 182), msg, font=F["toast"], fill=col + (int(255 * a),), anchor="mm")

    text(d, (W / 2, H - 14), ATTRIB, F["small"], (210, 210, 210), anchor="mm")
    return layer


# ---------------------------------------------------------------------- cards
def card_bg(base_bgr):
    im = Image.fromarray(cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)).filter(ImageFilter.GaussianBlur(9))
    return Image.blend(im, Image.new("RGB", (W, H), (6, 8, 12)), 0.62)


def intro_frames(S: Session, bg):
    out = []
    n = int(5.5 * FPS)
    lines = [("AUTONOMOUS WILDFIRE RECONNAISSANCE", F["title"], WHITE, 250),
             ("ArduPilot (H743 flight controller) SITL  +  Raspberry Pi 5 companion brain", F["title2"], (230, 230, 230), 320),
             ("Thermal camera + Pi Camera  ·  analog VTX to phone  ·  GPS fire mapping & spread rate", F["title2"], ORANGE, 356),
             ("F-9 Park, Islamabad  ·  real terrain, imagery & buildings  ·  simulated fire", F["sub"], GREY, 410)]
    for i in range(n):
        im = bg.copy().convert("RGBA")
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        for k, (s, f, col, y) in enumerate(lines):
            a = np.clip((i / FPS - 0.3 - 0.45 * k) * 2.5, 0, 1) * np.clip((n - i) / (0.6 * FPS), 0, 1)
            d.text((W / 2, y + (1 - a) * 12), s, font=f, fill=col + (int(255 * a),), anchor="mm")
        d.line((W / 2 - 160, 286, W / 2 + 160, 286), fill=ORANGE + (int(255 * np.clip(i / FPS - 0.5, 0, 1)),), width=3)
        out.append(Image.alpha_composite(im, lay).convert("RGB"))
    return out


def draw_dashed(d, pts, fill, width=2, dash=10):
    for a, b in zip(pts, pts[1:] + pts[:1]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(L / dash))
        for k in range(0, n, 2):
            p0 = (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
            p1 = (a[0] + (b[0] - a[0]) * min(k + 1, n) / n, a[1] + (b[1] - a[1]) * min(k + 1, n) / n)
            d.line((p0, p1), fill=fill, width=width)


def report_map(S: Session, size=560):
    rep = S.report or {}
    s = rep.get("summary", {})
    geo = rep.get("geo") or {}
    c = s.get("centroid") or ([S.det["lat"], S.det["lon"]] if getattr(S, "det", None) else None)
    if not c:
        return None
    dlat, dlon = 0.0024, 0.0029
    m = Mosaic("esri", 17, c[0] - dlat, c[1] - dlon, c[0] + dlat, c[1] + dlon)
    x0, y0 = ll_to_px(c[0] + dlat, c[1] - dlon, 17)
    x1, y1 = ll_to_px(c[0] - dlat, c[1] + dlon, 17)
    ox, oy = m.tx0 * 256, m.ty0 * 256
    crop = m.img[int(y0 - oy):int(y1 - oy), int(x0 - ox):int(x1 - ox)]
    im = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).resize((size, size), Image.LANCZOS)
    im = Image.blend(im, Image.new("RGB", im.size, (0, 0, 0)), 0.25).convert("RGBA")
    sx, sy = size / (x1 - x0), size / (y1 - y0)

    def P(lat, lon):
        px, py = ll_to_px(lat, lon, 17)
        return (float((px - x0) * sx), float((py - y0) * sy))
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    track = [P(x["vehicle"]["lat"], x["vehicle"]["lon"]) for x in S.tele[::5]
             if x["vehicle"].get("armed") and x["vehicle"].get("lat")]
    if len(track) > 1:
        d.line(track, fill=CYAN + (200,), width=2)
    for k, poly in (geo.get("projection") or {}).items():
        draw_dashed(d, [P(*p) for p in poly], YELLOW + (230,) if "60" in k else ORANGE + (230,), 2)
    for poly in geo.get("perimeter") or []:
        pts = [P(*p) for p in poly]
        d.polygon(pts, fill=(255, 40, 30, 60), outline=RED + (255,), width=3)
    for poly in geo.get("active") or []:
        d.polygon([P(*p) for p in poly], fill=(255, 150, 0, 150))
    for h in s.get("hotspots") or []:
        x, y = P(h["lat"], h["lon"])
        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 255, 255, 255), outline=(255, 60, 0, 255))
    # north arrow + scale
    d.polygon([(size - 30, 20), (size - 38, 42), (size - 22, 42)], fill=WHITE + (230,))
    text(d, (size - 30, 46), "N", F["cam"], WHITE, anchor="ma")
    m_per_px = 156543.03 * math.cos(math.radians(c[0])) / 2 ** 17 / sx
    L = 100 / m_per_px
    d.line((20, size - 24, 20 + L, size - 24), fill=WHITE + (255,), width=3)
    text(d, (20, size - 44), "100 m", F["cam"], WHITE)
    im = Image.alpha_composite(im, lay)
    return im


def report_frames(S: Session, bg):
    rep = (S.report or {}).get("summary", {})
    truth = S.tele[-1].get("truth") or {}
    mp = report_map(S)
    base = bg.copy().convert("RGBA")
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    text(d, (40, 30), "MISSION REPORT", F["h2"], ORANGE)
    text(d, (40, 70), "generated on the Raspberry Pi 5 · saved as JSON, KML (Google Earth), GeoJSON, CSV", F["sub"], GREY)
    if mp:
        base.paste(mp, (40, 112), mp)
        lg = [("fire perimeter", RED), ("active flame front", (255, 150, 0)), ("projected +30 min", ORANGE),
              ("projected +60 min", YELLOW), ("drone track", CYAN), ("hotspots", WHITE)]
        for i, (s, col) in enumerate(lg):
            xx = 40 + (i % 3) * 190
            yy = 680 + (i // 3) * 18 - 4
            d.rectangle((xx, yy + 5, xx + 14, yy + 9), fill=col)
            text(d, (xx + 20, yy), s, F["small"], (220, 220, 220), shadow=False)
    rows = [("Fire detected at", f"{rep['first_detection']['lat']:.5f} N, {rep['first_detection']['lon']:.5f} E"
             if rep.get("first_detection") else "—", ""),
            ("Fire centroid", f"{rep['centroid'][0]:.5f}, {rep['centroid'][1]:.5f}" if rep.get("centroid") else "—", ""),
            ("Burned area", f"{fmt(rep.get('area_m2'))} m²  ({fmt(rep.get('area_ha'), 2)} ha)", fmt(truth.get("area_m2"), 0, " m²")),
            ("Perimeter", fmt(rep.get("perimeter_m"), 0, " m"), ""),
            ("Head rate of spread", fmt(rep.get("head_ros_m_per_min"), 1, " m/min"), fmt(truth.get("head_ros_m_per_min"), 1, " m/min")),
            ("Spread toward", f"{fmt(rep.get('spread_dir_deg'))}° {rep.get('spread_dir') or ''}", fmt(truth.get("spread_direction_deg"), 0, "°")),
            ("Area growth", fmt(rep.get("growth_m2_per_min"), 0, " m²/min"), ""),
            ("Max temperature", fmt(rep.get("max_temp_c"), 0, " °C") + (" (sensor max)" if rep.get("sensor_saturated") else ""), ""),
            ("Fireline intensity", fmt(rep.get("byram_intensity_kw_m"), 0, " kW/m"), ""),
            ("Flame length", fmt(rep.get("flame_length_m"), 1, " m"), ""),
            ("Suppression", rep.get("suppression") or "—", ""),
            ("Hotspots logged", str(len(rep.get("hotspots") or [])), ""),
            ("Battery at landing", f"{rep.get('battery_end_pct', '—')} %", "")]
    x0, y0 = 640, 118
    rrect(d, (x0, y0, W - 36, y0 + 30 + 36 * len(rows)), 12, (10, 12, 16, 200))
    text(d, (x0 + 20, y0 + 10), "MEASURED BY THE DRONE", F["card_t"], ORANGE, shadow=False)
    text(d, (W - 56, y0 + 10), "SIM TRUTH", F["card_t"], (130, 200, 255), anchor="ra", shadow=False)
    for i, (k, mval, tv) in enumerate(rows):
        yy = y0 + 40 + 36 * i
        text(d, (x0 + 20, yy), k, F["card"], GREY, shadow=False)
        text(d, (x0 + 190, yy - 2), mval, F["card_v"], WHITE, shadow=False)
        if tv:
            text(d, (W - 56, yy), tv, F["card"], (130, 200, 255), anchor="ra", shadow=False)
    card = Image.alpha_composite(base, lay).convert("RGB")
    n = int(10 * FPS)
    return [Image.blend(bg.convert("RGB"), card, min(1, i / 12)) for i in range(n)]


def phone_frames(S: Session, bg):
    shots = [S.d / f"phone_{k}.jpg" for k in ("live", "map", "report")]
    shots = [p for p in shots if p.exists()]
    if not shots:
        return []
    base = bg.copy().convert("RGBA")
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    db = ImageDraw.Draw(base)  # phone bodies go under the screenshots, not on the overlay above them
    text(d, (W / 2, 40), "ON THE PHONE (5.8 GHz VTX receiver)", F["h2"], ORANGE, anchor="ma")
    ph = 560
    labels = {"live": "Live video + analysis", "map": "Perimeter & hotspots map", "report": "Final report + files"}
    for i, p in enumerate(shots):
        im = Image.open(p).convert("RGB")
        im = im.resize((int(im.width * ph / im.height), ph), Image.LANCZOS)
        x = int(W / 2 + (i - (len(shots) - 1) / 2) * (im.width + 60) - im.width / 2)
        rrect(db, (x - 10, 96, x + im.width + 10, 106 + ph + 10), 26, (25, 27, 32, 255), outline=(90, 95, 105, 255), width=2)
        base.paste(im, (x, 106))
        text(d, (x + im.width / 2, 106 + ph + 22), labels[p.stem.split("_")[1]], F["sub"], WHITE, anchor="ma")
    card = Image.alpha_composite(base, lay).convert("RGB")
    n = int(7 * FPS)
    return [Image.blend(bg.convert("RGB"), card, min(1, i / 12)) for i in range(n)]


def outro_frames(bg):
    out = []
    n = int(4 * FPS)
    for i in range(n):
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        a = min(1, i / 15) * min(1, (n - i) / 20)
        d.text((W / 2, 300), "Same brain code flies the real drone", font=F["h2"], fill=WHITE + (int(255 * a),), anchor="mm")
        d.text((W / 2, 350), "brain/ runs on the Raspberry Pi 5 · MAVLink to the H743 · OSD video to the VTX",
               font=F["sub"], fill=ORANGE + (int(255 * a),), anchor="mm")
        fr = Image.alpha_composite(bg.copy().convert("RGBA"), lay).convert("RGB")
        fade = min(1, (n - i) / 20)
        out.append(Image.blend(Image.new("RGB", (W, H)), fr, fade))
    return out


# ---------------------------------------------------------------------- main
def main(sess_dir):
    S = Session(Path(sess_dir))
    if not S.frames:
        raise SystemExit("no frames recorded")
    sp = speed_fn(S)
    # flight timeline: shared with tools/export_unreal.py so Unreal frames line up 1:1
    tl = S.d / "timeline.json"
    if tl.exists():
        T = json.loads(tl.read_text())
    else:
        T, t = [], S.ev.get("TAKEOFF", S.ft[0]) - 6
        t_end = min(S.ft[-1], S.ev.get("LANDED", S.ft[-1]) + 7)
        while t < t_end:
            T.append(t)
            t += sp(t) / FPS
    ue_dir = S.d / "unreal_render"
    ue = sorted([*ue_dir.glob("*.jpg"), *ue_dir.glob("*.jpeg")]) if ue_dir.exists() else []
    ue = {int(p.stem): p for p in ue if p.stem.isdigit()}

    def base_frame(k, t):
        if k in ue:
            im = cv2.imread(str(ue[k]))
            if im is not None:
                return cv2.resize(im, (W, H)) if im.shape[:2] != (H, W) else im
        return S.frame_at(t)
    if ue:
        print(f"[video] using {len(ue)} Unreal Engine frames")
    out_dir = ROOT / "videos"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"fire_recon_mission_{S.d.name}{'_unreal' if ue else ''}.mp4"
    writer = imageio_ffmpeg.write_frames(str(out), (W, H), fps=FPS, codec="libx264", pix_fmt_in="rgb24",
                                         pix_fmt_out="yuv420p", quality=None, macro_block_size=16,
                                         output_params=["-crf", "20", "-preset", "medium", "-movflags", "+faststart"])
    writer.send(None)

    def emit(img):
        writer.send(np.asarray(img.convert("RGB") if isinstance(img, Image.Image) else img).tobytes())

    # intro over a cinematic frame
    cine_t = next((x["t"] for x in S.tele if x.get("view") == "cine" and x["phase"] == "SURVEY"), S.ft[len(S.ft) // 2])
    ki = min(range(len(T)), key=lambda k: abs(T[k] - cine_t - 20))
    bg_intro = card_bg(base_frame(ki, T[ki]))
    for f in intro_frames(S, bg_intro):
        emit(f)

    vtx_cache, prev_view, fade_from, fade_k, last = {}, None, None, 0, None
    n = 0
    for k, t in enumerate(T):
        s = sp(t)
        x = S.tele_at(t)
        base = base_frame(k, t)
        if prev_view is not None and x.get("view") != prev_view and last is not None:
            fade_from, fade_k = last, 9
        prev_view = x.get("view")
        if fade_k > 0:
            a = 1 - fade_k / 10
            base = cv2.addWeighted(fade_from, 1 - a, base, a, 0)
            fade_k -= 1
        last = base
        img = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB)).convert("RGBA")
        img = Image.alpha_composite(img, overlay(S, t, s, vtx_cache))
        if n < 12:  # fade in from the intro
            img = Image.blend(Image.fromarray(np.asarray(bg_intro)).convert("RGBA"), img, n / 12)
        emit(img)
        n += 1
        if n % 300 == 0:
            print(f"[video] {n / FPS:.0f}s of flight footage rendered")

    bg_end = card_bg(last)
    for f in report_frames(S, bg_end):
        emit(f)
    for f in phone_frames(S, bg_end):
        emit(f)
    for f in outro_frames(bg_end):
        emit(f)
    writer.close()
    print(f"[video] saved {out}")
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sorted((ROOT / "recordings").glob("*"))[-1])
