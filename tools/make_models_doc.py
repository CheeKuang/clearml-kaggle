"""Build the "Chisel flex - models and training data" Word doc and upload it to ClearML.

    uv run --with python-docx python tools/make_models_doc.py            # build, save, upload
    uv run --with python-docx python tools/make_models_doc.py --no-upload

Where each part comes from:
  live models      <models_dir>/<class>.onnx.json   (threshold, architecture, task id: written by the export)
  backups          <models_dir>/_*/<class>.onnx.json and extra_model_dirs
  run details      ClearML, by task id: name, dates, status, dataset, best val IoU, epochs, augmentation
  datasets         ClearML datasets in the project: name, id, upload date
  everything else  tools/models_doc_notes.yaml (swap dates, kinds, notes, test results): edit it by hand

The upload goes to one ClearML task, "models-doc" in the project: artifact "models_doc" is always the newest,
and "models_doc_<YYYYMMDD-HHMM>" keeps every earlier build.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / "tools" / "models_doc_notes.yaml"
DEFAULT_OUT = Path.home() / "Desktop" / "Chisel flex - models and training data.docx"
DOC_TASK = "models-doc"
BASE_NAMES = {"domain-check", "serve-gate", "label-check", "resource-check", "Unet-resnet34", DOC_TASK}


# ----------------------------------------------------------------------------------------------- reading
def sidecars(folder: Path, where: str) -> list[dict]:
    """Every <class>.onnx.json in `folder`, with the file size of its .onnx."""
    out = []
    for js in sorted(folder.glob("*.onnx.json")):
        meta = json.loads(js.read_text())
        onnx = js.with_suffix("")                                   # road.onnx.json -> road.onnx
        out.append({"cls": js.name.split(".")[0], "where": where, "meta": meta,
                    "task_id": meta.get("source", {}).get("task_id", ""),
                    "size_mb": onnx.stat().st_size / 1e6 if onnx.exists() else None})
    return out


def collect_models(notes: dict) -> tuple[list[dict], list[dict]]:
    live_dir = (ROOT / notes["models_dir"]).resolve()
    live = sidecars(live_dir, live_dir.name)
    order = {c: i for i, c in enumerate(notes.get("class_order", []))}
    live.sort(key=lambda m: order.get(m["cls"], 99))
    others = [m for d in sorted(live_dir.glob("_*")) if d.is_dir() for m in sidecars(d, f"{live_dir.name}/{d.name}")]
    for extra in notes.get("extra_model_dirs", []):
        d = (ROOT / extra).resolve()
        if d.is_dir():
            others += sidecars(d, d.name)
    live_ids = {m["task_id"] for m in live}
    return live, [m for m in others if m["task_id"] not in live_ids]


@lru_cache(maxsize=None)
def datasets(project: str) -> dict[str, dict]:
    from clearml import Dataset
    return {d["id"]: d for d in Dataset.list_datasets(dataset_project=project, only_completed=False)}


@lru_cache(maxsize=None)
def run_info(task_id: str, project: str) -> dict:
    """What ClearML knows about one training run. Empty dict if the task is gone."""
    from clearml import Task
    try:
        t = Task.get_task(task_id=task_id)
    except Exception:
        return {}
    p = t.get_parameters() or {}
    ds_id = p.get("Resolved/data.clearml_dataset_id") or ""
    ds = datasets(project).get(ds_id, {})
    metrics = t.get_last_scalar_metrics() or {}
    best = metrics.get("val", {}).get("iou", {}).get("max")
    status = str(t.get_status())
    return {
        "name": t.name, "status": status, "project": t.get_project_name(),
        "created": t.data.created, "completed": t.data.completed,
        "dataset": ds.get("name") or (ds_id[:8] if ds_id else "?"),
        "best_iou": best, "epochs": p.get("Resolved/train.epochs", "?"),
        "freeze": freeze_text(p),
        "weather": p.get("Resolved/augment.photometric.enabled") == "true",
        "model": f"{p.get('Resolved/model.arch', '?')} {p.get('Resolved/model.encoder_name', '')}".strip(),
        "url": t.get_output_log_web_page(),
    }


def project_runs(project: str) -> list[dict]:
    """Every non-archived training run in the project (gate and base tasks left out), oldest first."""
    from clearml.backend_api.session.client import APIClient
    c = APIClient()
    pid = c.projects.get_all(name=project)[0].id
    tasks, page = [], 0
    while batch := c.tasks.get_all(project=[pid], system_tags=["-archived"], page=page, page_size=100,
                                   order_by=["created"], only_fields=["id", "name"]):
        tasks += batch
        page += 1
    return [{"id": t.id, **run_info(t.id, project)} for t in tasks if t.name not in BASE_NAMES]


# ----------------------------------------------------------------------------------------------- helpers
def freeze_text(p: dict) -> str:
    if p.get("Resolved/train.freeze_encoder") != "true":
        return "-"
    at = p.get("Resolved/train.unfreeze_at_epoch")
    return f"until epoch {at}" if at not in (None, "", "null", "None") else "whole run"


def name_warnings(runs: list[dict]) -> list[str]:
    """Runs whose <class>-<model>-<data>-... name disagrees with what ClearML recorded."""
    out = []
    for r in runs:
        n, model = r["name"].lower(), r.get("model", "").lower()
        if n.startswith("train_"):                                  # old-style name: nothing to check
            continue
        arch = "segformer" if "segformer" in model else "deeplabv3plus" if "deeplab" in model else "unet"
        if f"-{arch}-" not in f"-{n}-":
            out.append(f"{r['id'][:8]} '{r['name']}': name says otherwise, ClearML model is {r['model']}")
        if r.get("dataset", "?") not in ("?", "") and r["dataset"].replace("-", "") not in n.replace("-", ""):
            out.append(f"{r['id'][:8]} '{r['name']}': ClearML dataset is {r['dataset']}")
    return out


def day(d) -> str:
    if not d:
        return "?"
    if isinstance(d, str):
        d = dt.date.fromisoformat(d[:10])
    return f"{d.day} {d:%b %Y}"


def iou(v) -> str:
    return f"{v:.3f}" if isinstance(v, (int, float)) else "?"


def note(notes: dict, task_id: str, key: str, default: str = "") -> str:
    return (notes.get("models") or {}).get(task_id[:8], {}).get(key, default)


def timeline(notes: dict, runs: list[dict], models: list[dict], project: str) -> list[tuple[str, str, str]]:
    """(date, what, source) rows: the exported models' training and any run still going (ClearML), dataset
    uploads (ClearML), plus notes.yaml events. Section 4 has the creation date of every other run."""
    rows, seen = [], set()
    active = [r for r in runs if r["status"] in ("in_progress", "queued")]
    for r in [{"id": m["task_id"], **run_info(m["task_id"], project)} for m in models if m["task_id"]] + active:
        if r["id"] in seen or not r.get("name"):
            continue
        seen.add(r["id"])
        when = r["completed"] or r["created"]
        what = "Finished training" if r["completed"] else f"Started training ({r['status']})"
        rows.append((when.date().isoformat(), f"{what} ‘{r['name']}’ ({r['id'][:8]}, dataset {r['dataset']})", "ClearML"))
    for d in datasets(project).values():
        if d.get("created"):
            rows.append((str(d["created"])[:10], f"Dataset ‘{d['name']}’ uploaded ({d['id'][:8]})", "ClearML"))
    for e in notes.get("events") or []:
        rows.append((str(e["date"]), e["text"], "notes"))
    return sorted(rows)


# ----------------------------------------------------------------------------------------------- document
def build(notes: dict, out: Path) -> dict:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor

    project = notes["clearml_project"]
    live, others = collect_models(notes)
    runs = project_runs(project)

    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(0.8)
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(10)

    def para(text, size=None, italic=False, bold=False, grey=False):
        r = doc.add_paragraph().add_run(text)
        r.italic, r.bold = italic, bold
        if size:
            r.font.size = Pt(size)
        if grey:
            r.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

    def table(header, rows, size=8.5):
        t = doc.add_table(rows=1, cols=len(header))
        t.style = "Light Grid Accent 1"
        for i, h in enumerate(header):
            t.rows[0].cells[i].text = str(h)
        for row in rows:
            for c, v in zip(t.add_row().cells, row):
                c.text = str(v)
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    for run in p.runs:
                        run.font.size = Pt(size)
        doc.add_paragraph()

    now = dt.datetime.now()
    doc.add_heading(notes["title"], 0)
    para(f"Built {now:%d %b %Y %H:%M} by tools/make_models_doc.py. Model rows come from the .onnx.json files and "
         f"ClearML (project {project}); swap dates, kinds and notes come from tools/models_doc_notes.yaml.",
         italic=True, grey=True, size=9)

    def model_row(m, with_where=False):
        r = run_info(m["task_id"], project) if m["task_id"] else {}
        row = [m["cls"].capitalize(), note(notes, m["task_id"], "kind", m["meta"].get("architecture", "?")),
               m["meta"].get("threshold", "?"), r.get("dataset", m["meta"].get("data_definition", "?")),
               f"{r.get('name', '?')} ({m['task_id'][:8]})", day(r.get("completed") or r.get("created")),
               iou(r.get("best_iou"))]
        if with_where:
            row.insert(1, m["where"])
        return row + [note(notes, m["task_id"], "note")]

    doc.add_heading("1. The models live now", 1)
    para(f"Folder {notes['models_dir']}. Merge order (first class wins): {', '.join(notes.get('class_order', []))}.", size=9)
    table(["Class", "Kind", "Threshold", "Dataset", "ClearML run", "Trained", "Best val IoU", "Note"],
          [model_row(m) for m in live])
    para("Best val IoU is the training run's own score on its validation set (which also picked the epoch and "
         "threshold), so it is a little optimistic, and runs on different datasets are not comparable.", size=9)

    doc.add_heading("2. Backups and other exported models", 1)
    table(["Class", "Folder", "Kind", "Threshold", "Dataset", "ClearML run", "Trained", "Best val IoU", "Note"],
          [model_row(m, with_where=True) for m in others], size=8)
    para("To put a backup live: copy its <class>.onnx and <class>.onnx.json into the live folder, restart the "
         "server, add an event to tools/models_doc_notes.yaml, and run this script again.", size=9)

    doc.add_heading("3. Training data (ClearML datasets)", 1)
    table(["Dataset", "Id", "Uploaded"],
          [[d["name"], d["id"], day(str(d.get("created"))[:10])]
           for d in sorted(datasets(project).values(), key=lambda d: str(d.get("created")))])

    doc.add_heading("4. Every training run in ClearML", 1)
    para(f"Non-archived runs in {project} (gate and base tasks left out). The four original models are in the "
         f"hidden .pipelines folder and appear in sections 1 and 2.", size=9)
    table(["Run", "Id", "Status", "Model", "Dataset", "Epochs", "Freeze to", "Weather aug", "Created", "Best val IoU"],
          [[r["name"], r["id"][:8], r["status"], r["model"], r["dataset"], r["epochs"], r["freeze"] or "-",
            "yes" if r["weather"] else "no", day(r["created"]), iou(r["best_iou"])] for r in runs], size=7.5)

    doc.add_heading("5. Dates", 1)
    para("Training and dataset dates from ClearML; swaps and other changes from the notes file.", size=9)
    table(["Date", "What happened", "Source"], [[day(d), w, s] for d, w, s in timeline(notes, runs, live + others, project)])

    for n, s in enumerate(notes.get("sections") or [], start=6):
        doc.add_heading(f"{n}. {s['heading']}", 1)
        if s.get("text"):
            para(s["text"], size=9)
        for lead, text in s.get("bullets") or []:
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(lead).bold = True
            p.add_run(text)
        if s.get("table"):
            table(s["table"]["header"], s["table"]["rows"])

    warnings = name_warnings(runs)
    if warnings:
        doc.add_heading("Run names that disagree with ClearML", 2)
        for w in warnings:
            doc.add_paragraph(w, style="List Bullet")
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return {"live": [model_row(m) for m in live], "warnings": warnings}


# ----------------------------------------------------------------------------------------------- upload
def upload(out: Path, project: str, live_rows: list[list]) -> str:
    """Attach the doc to the single "models-doc" task (created the first time)."""
    import pandas as pd
    from clearml import Task

    found = Task.get_tasks(project_name=project, task_name=f"^{DOC_TASK}$", allow_archived=False)
    task = max(found, key=lambda t: t.data.created) if found else Task.create(
        project_name=project, task_name=DOC_TASK, task_type=Task.TaskTypes.custom)
    task.mark_started(force=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    task.upload_artifact("models_doc", artifact_object=str(out), wait_on_upload=True)
    task.upload_artifact(f"models_doc_{stamp}", artifact_object=str(out), wait_on_upload=True)
    cols = ["Class", "Kind", "Threshold", "Dataset", "ClearML run", "Trained", "Best val IoU", "Note"]
    task.get_logger().report_table("Live models", stamp, iteration=0, table_plot=pd.DataFrame(live_rows, columns=cols))
    task.flush(wait_for_uploads=True)
    task.mark_completed(force=True)
    return task.get_output_log_web_page()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--notes", type=Path, default=NOTES)
    ap.add_argument("--no-upload", action="store_true")
    a = ap.parse_args()
    notes = yaml.safe_load(a.notes.read_text())
    res = build(notes, a.out)
    print(f"saved {a.out} ({os.path.getsize(a.out) / 1e3:.0f} KB)")
    for w in res["warnings"]:
        print("WARNING name:", w)
    if not a.no_upload:
        print("uploaded to", upload(a.out, notes["clearml_project"], res["live"]))


if __name__ == "__main__":
    main()
