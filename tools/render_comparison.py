"""Run crops through several model sets (one model server each, one after another) and save the segmentation overlays.

  <chisel-oem-test venv>/python tools/render_comparison.py <models root with one folder per variation> <out dir> <crop.png> [<crop.png> ...]
Per variation: start ~/Desktop/chisel-oem-test/server.py on port 3010 with MODELS_DIRECTORY=<folder> (road gap closing off, so only the models
differ), POST every crop as the Chisel service does, paint the returned masks (building purple, road yellow, water blue, vegetation green) over
the crop, outline the circle in red and write <out>/<variation>/<crop>.jpg. Also writes areas.csv (class areas in m2 per variation and crop)."""
import base64, csv, io, os, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np, requests
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None
root, out, crops = Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]
SERVER = Path.home() / "Desktop/chisel-oem-test"; PORT = 3010; M2_PER_PX = 0.36; SHOW = 1000
ORDER = ["yolo_old", "A_unet", "B_freeze8", "C_segformer", "best_mix"]
variants = [v for v in ORDER if (root / v).is_dir() and (not os.getenv("VARIANTS") or v in os.getenv("VARIANTS").split(","))]   # VARIANTS="A_unet,C_segformer" re-renders only those

def port_pids():
    return subprocess.run(["lsof", "-ti", f"tcp:{PORT}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()

def free_port():
    """The server runs its model in child processes: killing only the parent leaves the old server answering on the port, and the next
    variation's requests silently go to the OLD models. Kill whatever listens, and wait until nothing does."""
    for _ in range(30):
        pids = port_pids()
        if not pids: return
        subprocess.run(["kill", "-9", *pids]); time.sleep(1)
    raise RuntimeError(f"port {PORT} is still in use")

def start(folder):
    free_port()
    env = {**os.environ, "MODELS_DIRECTORY": str(folder), "PORT": str(PORT), "GAP_CLOSING": ""}
    p = subprocess.Popen([str(SERVER / ".venv/bin/python"), "server.py"], cwd=SERVER, env=env, stdout=open(out / f"server_{folder.name}.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200: return p
        except Exception: pass
        time.sleep(2)
    raise RuntimeError(f"server for {folder.name} did not start")

def paint(rgba, result):
    base = Image.fromarray(rgba).convert("RGBA"); areas = {}
    for m in result:
        areas[m["category"]] = round(m["area"])
        if m["category"] == "open": continue
        mask = cv2.imdecode(np.frombuffer(base64.b64decode(m["mask_image"]), np.uint8), cv2.IMREAD_UNCHANGED)
        base = Image.alpha_composite(base, Image.fromarray(cv2.cvtColor(mask, cv2.COLOR_BGRA2RGBA)))
    return base, areas

def finish(img, alpha):
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255)); bg.alpha_composite(img)
    h = max(1, round(SHOW * img.height / img.width)); small = bg.convert("RGB").resize((SHOW, h), Image.LANCZOS)
    a = np.array(Image.fromarray(alpha).resize((SHOW, h)))   # red ring where the crop's circle ends
    ring = (cv2.dilate((a > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) - cv2.erode((a > 0).astype(np.uint8), np.ones((5, 5), np.uint8))) > 0
    arr = np.array(small); arr[ring] = (220, 60, 60); return Image.fromarray(arr)

out.mkdir(parents=True, exist_ok=True); rows = []
if os.getenv("VARIANTS") and (out / "areas.csv").exists():
    keep = [r for r in csv.DictReader(open(out / "areas.csv")) if r["variation"] not in variants]
    rows = [{k: (float(v) if k == "seconds" else (int(v) if k not in ("variation", "crop") and v else v)) for k, v in r.items()} for r in keep]
for c in crops:
    rgba = np.array(Image.open(c).convert("RGBA")); (out / "original").mkdir(exist_ok=True)
    finish(Image.fromarray(rgba), rgba[..., 3]).save(out / "original" / f"{c.stem}.jpg", quality=88)
for v in variants:
    (out / v).mkdir(exist_ok=True); srv = start(root / v)
    try:
        for c in crops:
            raw = c.read_bytes(); rgba = np.array(Image.open(io.BytesIO(raw)).convert("RGBA")); vis = int((rgba[..., 3] > 0).sum()); t0 = time.time()
            r = requests.post(f"http://127.0.0.1:{PORT}/predict", json={"map_segment_image": base64.b64encode(raw).decode(), "total_area": vis * M2_PER_PX}, timeout=1200); r.raise_for_status()
            img, areas = paint(rgba, r.json()["result"]); finish(img, rgba[..., 3]).save(out / v / f"{c.stem}.jpg", quality=88)
            rows.append({"variation": v, "crop": c.stem, "seconds": round(time.time() - t0, 1), **areas}); print(f"{v:12} {c.stem} {rows[-1]['seconds']:6.1f}s {areas}", flush=True)
    finally:
        srv.terminate(); free_port()
keys = ["variation", "crop", "seconds", "building", "road", "water", "vegetation", "open"]
with open(out / "areas.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
print("ALLDONE", flush=True)
