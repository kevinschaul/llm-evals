import base64
import io
import math
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

BBOX = (-77.0598, 38.8772, -77.0139, 38.9022)
WIDTH = 560
ZOOM = 15
TILE_DIR = Path(__file__).parent / "tiles"
TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
USER_AGENT = "llm-evals-street-closures/0.1 (tile cache for thumbnails)"
LINE_COLOR = (192, 57, 43)


def _world_px(lon, lat):
    scale = 256 * 2**ZOOM
    x = (lon + 180) / 360 * scale
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * scale
    return x, y


def _tile(x, y):
    path = TILE_DIR / str(ZOOM) / str(x) / f"{y}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            TILE_URL.format(z=ZOOM, x=x, y=y), headers={"User-Agent": USER_AGENT}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            path.write_bytes(resp.read())
        time.sleep(0.25)
    return Image.open(path).convert("RGB")


def _basemap():
    w, s, e, n = BBOX
    left, top = _world_px(w, n)
    right, bottom = _world_px(e, s)
    x0, x1 = int(left // 256), int(right // 256)
    y0, y1 = int(top // 256), int(bottom // 256)
    mosaic = Image.new("RGB", ((x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256))
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            mosaic.paste(_tile(x, y), ((x - x0) * 256, (y - y0) * 256))
    crop = mosaic.crop(
        (
            round(left - x0 * 256),
            round(top - y0 * 256),
            round(right - x0 * 256),
            round(bottom - y0 * 256),
        )
    )
    scale = WIDTH / (right - left)
    img = crop.resize((WIDTH, round(crop.height * scale)), Image.LANCZOS)
    gray = img.convert("L").point(lambda v: 255 - (255 - v) * 0.7)
    return gray.convert("RGB"), (left, top, scale)


def _lines(data):
    if not isinstance(data, dict):
        return
    for f in data.get("features") or []:
        g = f.get("geometry") if isinstance(f, dict) else None
        if not isinstance(g, dict):
            continue
        coords = g.get("coordinates")
        if g.get("type") == "LineString":
            yield coords
        elif g.get("type") == "MultiLineString":
            yield from coords or []


def thumbnail_data_uri(candidate) -> str:
    img, (left, top, scale) = _basemap()
    draw = ImageDraw.Draw(img)
    for line in _lines(candidate):
        try:
            pts = []
            for p in line:
                x, y = _world_px(p[0], p[1])
                pts.append(((x - left) * scale, (y - top) * scale))
        except (TypeError, IndexError):
            continue
        if len(pts) >= 2:
            draw.line(pts, fill=LINE_COLOR, width=5, joint="curve")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
