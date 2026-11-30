"""Send the same Chisel crops to the three model servers (old YOLO, new fixed-1280, flex) and compare what comes back.

  python docs/learn_chisel/compare_servers.py old=3000 new=3001 flex=3003 [--inputs <folder>]     (servers must be running)

The request is exactly what the Chisel backend sends (lectern-chisel-service/src/libs/model_service.py):
  POST /predict {"map_segment_image": <base64 PNG>, "total_area": <m2>}  ->  {"result": [{"category", "area", "mask_image"}]}
total_area here = visible pixels x 0.36 m2 (0.6 m per pixel), as in chisel-oem-test/run_test.py; the real backend sends the
area the user drew. Writes overlays and masks to docs/images/chisel_explained/ and the numbers to compare_servers.json.
"""
import base64, io, json, sys, time
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None
OUT = Path(__file__).resolve().parents[1] / "images" / "chisel_explained"
OUT.mkdir(parents=True, exist_ok=True)
GSD = 0.6
args = [a for a in sys.argv[1:] if "=" in a]
servers = dict(a.split("=") for a in args)
inputs = Path(sys.argv[sys.argv.index("--inputs") + 1]) if "--inputs" in sys.argv else Path("/Users/khoocheekuang/Desktop/chisel-oem-test/inputs")
names = ["sg_932d8e83.png", "sg_fe0b9389.png"]          # 1677 x 1677 (large path) and 249 x 469 (small path)

report = {}
for name in names:
    raw = (inputs / name).read_bytes()
    rgba = np.array(Image.open(io.BytesIO(raw)).convert("RGBA"))
    visible = int((rgba[..., 3] > 0).sum())
    body = {"map_segment_image": base64.b64encode(raw).decode(), "total_area": visible * GSD * GSD}
    report[name] = {"size_wh": [rgba.shape[1], rgba.shape[0]], "visible_px": visible, "total_area_m2": visible * GSD * GSD, "servers": {}}
    panels = [("image", Image.fromarray(rgba).convert("RGB"))]
    masks = {}
    for server, port in servers.items():
        t0 = time.time()
        r = requests.post(f"http://127.0.0.1:{port}/predict", json=body, timeout=900)
        r.raise_for_status()
        seconds = time.time() - t0
        overlay = Image.fromarray(rgba[..., :3]).convert("RGBA")
        row = {"seconds": round(seconds, 2), "area_m2": {}, "pixels": {}}
        for m in r.json()["result"]:
            png = base64.b64decode(m["mask_image"])
            bgra = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
            on = bgra[..., 3] > 0
            masks[server, m["category"]] = on
            row["area_m2"][m["category"]] = round(m["area"], 1)
            row["pixels"][m["category"]] = int(on.sum())
            overlay = Image.alpha_composite(overlay, Image.fromarray(cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)))
        report[name]["servers"][server] = row
        panels.append((f"{server}  ({seconds:.1f} s)", overlay.convert("RGB")))
        print(f"{name}: {server} {seconds:.1f} s", {c: round(a) for c, a in row["area_m2"].items()}, flush=True)
    # agreement between servers, per class: IoU of the returned masks
    agree = {}
    pairs = [(a, b) for i, a in enumerate(servers) for b in list(servers)[i + 1:]]
    for a, b in pairs:
        for c in ("building", "road", "water", "vegetation", "open"):
            ma, mb = masks.get((a, c)), masks.get((b, c))
            if ma is None or mb is None:
                continue
            union = (ma | mb).sum()
            agree[f"{a}~{b}:{c}"] = round(float((ma & mb).sum() / union), 3) if union else None
    report[name]["mask_iou_between_servers"] = agree
    # side-by-side figure
    W = 520
    ps = [(t, p.resize((W, max(1, round(p.height * W / p.width))))) for t, p in panels]
    fig = Image.new("RGB", (W * len(ps) + 8 * (len(ps) - 1), ps[0][1].height + 24), "white")
    d = ImageDraw.Draw(fig)
    for i, (t, p) in enumerate(ps):
        fig.paste(p, (i * (W + 8), 24)); d.text((i * (W + 8) + 4, 6), t, fill="black")
    fig.save(OUT / f"{Path(name).stem}_compare.png")
    # one class at a time, the road masks (white = road)
    for c in ("road",):
        row = [Image.fromarray((masks[s, c] * 255).astype(np.uint8)).convert("RGB") for s in servers if (s, c) in masks]
        row = [p.resize((W, max(1, round(p.height * W / p.width)))) for p in row]
        fig = Image.new("RGB", (W * len(row) + 8 * (len(row) - 1), row[0].height + 24), "white"); d = ImageDraw.Draw(fig)
        for i, (s, p) in enumerate(zip(servers, row)):
            fig.paste(p, (i * (W + 8), 24)); d.text((i * (W + 8) + 4, 6), f"{s}: {c}", fill="black")
        fig.save(OUT / f"{Path(name).stem}_{c}_masks.png")
(OUT / "compare_servers.json").write_text(json.dumps(report, indent=2))
print(json.dumps({n: report[n]["mask_iou_between_servers"] for n in report}, indent=1))
