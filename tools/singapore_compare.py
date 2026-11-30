"""Blind side-by-side comparison of two models for ONE class on the Singapore tiles (no labels needed).

  python tools/singapore_compare.py <class> <model A .onnx> <model B .onnx> [--n 40] [--out data/singapore/compare_<class>.html]

A model may also be `flex`: the deployed flex model, read from data/singapore/prelabel/<class>/ (already computed).
Each .onnx needs its .onnx.json info file (threshold). Predictions are made the server's way: 1280 px slices of the full crop at
native scale (see singapore_prelabel.py), then cut to the tile.
The page shows image | left | right, with A and B in a random order per tile (blind). Keys: 1 = left better, 2 = right better,
3 = same, Backspace = back. Results stay in the browser (localStorage) and the "Download results" button saves a JSON; the score
(A wins / B wins / same) is shown at the end."""
import argparse
import base64
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).parent))
import singapore_prelabel as sp  # noqa: E402

COLOR = {"road": (255, 200, 0), "building": (255, 0, 0), "water": (0, 120, 255), "vegetation": (0, 200, 0)}


def masks_for(spec: str, cls: str, rows: list[dict], raw: Path, data: Path) -> dict[str, np.ndarray]:
    if spec == "flex":
        return {r["id"]: cv2.imread(str(data / "prelabel" / cls / f"{r['id']}.png"), 0) > 0 for r in rows}
    thr = json.loads(Path(spec + ".json").read_text())["threshold"]
    models = {cls: (ort.InferenceSession(spec, providers=["CPUExecutionProvider"]), thr)}
    out = {}
    for crop in sorted({r["crop"] for r in rows}):
        rgba = cv2.cvtColor(cv2.imread(str(raw / crop), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        rgb = np.where(rgba[..., 3:] > 0, rgba[..., :3], 0).astype(np.uint8)
        full = sp.predict_full(rgb, models)[cls]
        for r in rows:
            if r["crop"] == crop:
                y, x = int(r["row"]), int(r["col"])
                out[r["id"]] = full[y:y + sp.TILE, x:x + sp.TILE]
        print(f"  {Path(spec).name}: {crop}", flush=True)
    return out


def overlay(rgb: np.ndarray, m: np.ndarray, cls: str) -> np.ndarray:
    o = rgb.astype(float).copy()
    o[m] = 0.6 * o[m] + 0.4 * np.array(COLOR[cls])
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    o = o.astype(np.uint8)
    cv2.drawContours(o, cnts, -1, COLOR[cls], 2)
    return o


def jpg(rgb: np.ndarray) -> str:
    ok, b = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(b.tobytes()).decode()


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Model Comparison</title><style>
:root{--bg:#f6f6f4;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#ddd;--acc:#2f6fdb}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecece8;--mut:#9a9a94;--card:#222220;--line:#3a3a37;--acc:#6f9cf0}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,sans-serif}
header{padding:12px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;border-bottom:1px solid var(--line)}
h1{font-size:17px;margin:0}.mut{color:var(--mut)}
main{padding:12px 16px}.row{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
figure img{width:100%;display:block}figcaption{padding:6px 10px;font-weight:600}
.btns{display:flex;gap:10px;margin:14px 0;flex-wrap:wrap}
button{font:inherit;padding:10px 16px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.p{background:var(--acc);color:#fff;border-color:var(--acc)}
#done{display:none;font-size:17px}
@media (max-width:700px){.row{grid-template-columns:1fr}}
</style></head><body>
<header><h1>__TITLE__</h1><span class="mut" id="prog"></span><span class="mut">Keys: 1 left better · 2 right better · 3 same · Backspace back</span>
<button onclick="dl()">Download results</button></header>
<main><div id="view"><div class="mut" id="meta"></div><div class="row">
<figure><img id="i0"><figcaption>Image</figcaption></figure>
<figure><img id="i1"><figcaption>Left</figcaption></figure>
<figure><img id="i2"><figcaption>Right</figcaption></figure></div>
<div class="btns"><button class="p" onclick="vote('L')">1 · Left better</button><button class="p" onclick="vote('R')">2 · Right better</button>
<button onclick="vote('S')">3 · Same</button><button onclick="back()">Back</button></div></div>
<div id="done"></div></main>
<script>
const T=__TILES__, KEY="cmp:__KEYNAME__";
let votes={};try{votes=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
let i=T.findIndex(t=>!(t.id in votes));if(i<0)i=T.length;
function save(){try{localStorage.setItem(KEY,JSON.stringify(votes))}catch(e){}}
function show(){document.getElementById("prog").textContent=Math.min(i+1,T.length)+" / "+T.length;
 if(i>=T.length){finish();return}document.getElementById("view").style.display="";document.getElementById("done").style.display="none";
 const t=T[i];document.getElementById("meta").textContent=t.type+" · "+t.area+" · "+t.id;
 i0.src=t.img;i1.src=t.left;i2.src=t.right}
function vote(v){if(i>=T.length)return;const t=T[i];votes[t.id]=v==="S"?"same":((v==="L")===(t.leftIs==="A")?"A":"B");save();i++;show()}
function back(){if(i>0){i--;show()}}
function tally(){const c={A:0,B:0,same:0};Object.values(votes).forEach(v=>c[v]++);return c}
function finish(){const c=tally();document.getElementById("view").style.display="none";const d=document.getElementById("done");d.style.display="block";
 d.innerHTML="<p><b>Done.</b> A (__A__) better: <b>"+c.A+"</b> · B (__B__) better: <b>"+c.B+"</b> · same: <b>"+c.same+"</b></p><p class='mut'>Press Download results and tell Claude.</p>"}
function dl(){const b=new Blob([JSON.stringify({cls:"__CLS__",A:"__A__",B:"__B__",votes,tally:tally()},null,1)],{type:"application/json"});
 const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="compare___KEYNAME__.json";a.click()}
document.addEventListener("keydown",e=>{if(e.key==="1")vote("L");else if(e.key==="2")vote("R");else if(e.key==="3")vote("S");else if(e.key==="Backspace"){e.preventDefault();back()}});
show();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cls", choices=sp.CLASSES)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--raw", default="data/singapore_raw")
    ap.add_argument("--data", default="data/singapore")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    raw, data = Path(a.raw), Path(a.data)
    rows = list(csv.DictReader(open(data / "tiles.csv")))
    ma, mb = masks_for(a.a, a.cls, rows, raw, data), masks_for(a.b, a.cls, rows, raw, data)
    # only tiles where at least one model marks the class, and where the two disagree on at least 0.5% of the pixels
    keep = [r for r in rows if (ma[r["id"]].mean() > 0.01 or mb[r["id"]].mean() > 0.01) and (ma[r["id"]] != mb[r["id"]]).mean() > 0.005]
    rng = np.random.default_rng(a.seed)
    keep = [keep[k] for k in rng.permutation(len(keep))[:a.n]]
    tiles = []
    for r in keep:
        rgb = cv2.cvtColor(cv2.imread(str(data / "tiles" / f"{r['id']}.png")), cv2.COLOR_BGR2RGB)
        oa, ob = overlay(rgb, ma[r["id"]], a.cls), overlay(rgb, mb[r["id"]], a.cls)
        left_is_a = bool(rng.integers(2))
        tiles.append({"id": r["id"], "type": r["type"], "area": r["area"], "img": jpg(rgb), "leftIs": "A" if left_is_a else "B",
                      "left": jpg(oa if left_is_a else ob), "right": jpg(ob if left_is_a else oa)})
    name_a, name_b = Path(a.a).parent.name if a.a != "flex" else "flex", Path(a.b).parent.name if a.b != "flex" else "flex"
    keyname = f"{a.cls}_{name_a}_vs_{name_b}"
    html = (PAGE.replace("__TILES__", json.dumps(tiles)).replace("__TITLE__", f"{a.cls}: which prediction is better?")
            .replace("__KEYNAME__", keyname).replace("__A__", name_a).replace("__B__", name_b).replace("__CLS__", a.cls))
    out = Path(a.out or data / f"compare_{keyname}.html")
    out.write_text(html)
    print(f"{len(tiles)} tiles where the two disagree (of {len(rows)}) -> {out}")


if __name__ == "__main__":
    main()
