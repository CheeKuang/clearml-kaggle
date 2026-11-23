"""Create the Label Studio project for the Singapore test set and load the tiles and pre-labels.

  LS_URL=http://localhost:8085 LS_EMAIL=<login email> LS_PASSWORD=<password> python tools/singapore_labelstudio_setup.py [--data data/singapore]

Needs Label Studio running with LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true and LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=<abs path of --data>.
One brush layer per class. Tiles with scratch=1 get no pre-annotation (label them from nothing). Tasks open in random order."""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import requests
try:
    from label_studio_sdk.converter.brush import mask2rle     # label-studio-sdk >= 1
except ImportError:
    from label_studio_converter.brush import mask2rle         # older separate package

CLASSES = ["road", "building", "water", "vegetation"]
COLORS = {"road": "#FFC800", "building": "#FF0000", "water": "#0078FF", "vegetation": "#00C800"}

CONFIG = """<View>
  <Header value="Paint every pixel of each class. Pre-labels come from the current model: fix them, do not trust them."/>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <BrushLabels name="tag" toName="image">
""" + "\n".join(f'    <Label value="{c}" background="{COLORS[c]}"/>' for c in CLASSES) + """
  </BrushLabels>
</View>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/singapore")
    ap.add_argument("--title", default="Singapore test set")
    a = ap.parse_args()
    data = Path(a.data).resolve()
    url = os.environ.get("LS_URL", "http://localhost:8085")
    s = requests.Session()                      # sign in like the browser does: Label Studio 1.23 turned legacy API tokens off
    s.get(f"{url}/user/login/")
    r = s.post(f"{url}/user/login/", data={"email": os.environ["LS_EMAIL"], "password": os.environ["LS_PASSWORD"],
                                           "csrfmiddlewaretoken": s.cookies["csrftoken"]}, headers={"Referer": url})
    r.raise_for_status()
    H = {"X-CSRFToken": s.cookies["csrftoken"], "Referer": url}
    r = s.post(f"{url}/api/projects", headers=H, json={"title": a.title, "label_config": CONFIG, "sampling": "Uniform sampling",
                                                               "description": "Singapore test tiles, 640 px, 0.6 m/px"})
    r.raise_for_status()
    pid = r.json()["id"]
    tasks = []
    for t in csv.DictReader(open(data / "tiles.csv")):
        img = cv2.imread(str(data / "tiles" / f"{t['id']}.png"))
        h, w = img.shape[:2]
        task = {"data": {"image": f"/data/local-files/?d=tiles/{t['id']}.png", "tile": t["id"], "type": t["type"], "area": t["area"],
                         "scratch": int(t["scratch"])}}
        if not int(t["scratch"]):
            results = []
            for c in CLASSES:
                m = cv2.imread(str(data / "prelabel" / c / f"{t['id']}.png"), 0)
                if (m > 0).any():
                    results.append({"from_name": "tag", "to_name": "image", "type": "brushlabels", "original_width": w, "original_height": h,
                                    "image_rotation": 0, "value": {"format": "rle", "rle": mask2rle(m), "brushlabels": [c]}})
            task["predictions"] = [{"model_version": "flex-models-2026-11", "result": results}]
        tasks.append(task)
    r = s.post(f"{url}/api/projects/{pid}/import?commit_to_project=true", headers=H, json=tasks)
    r.raise_for_status()
    print(f"project {pid}: {len(tasks)} tasks loaded ({sum(t['data']['scratch'] for t in tasks)} scratch) -> {url}/projects/{pid}/")


if __name__ == "__main__":
    main()
