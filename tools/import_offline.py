"""Upload a run recorded with CHISEL_OFFLINE=record to the ClearML server, as a normal Task.

  python -m tools.import_offline <session.zip> [<session2.zip> ...]

The zip path is printed at the end of the offline run ("ClearML Task: Offline session stored in ...");
by default it lies under ~/.clearml/cache/offline/. Metrics, logs, the configuration and the artifacts
(checkpoint, ONNX, run_config) are uploaded; the new Task id is printed.
"""
from __future__ import annotations

import sys
from pathlib import Path

from clearml import Task


def main():
    zips = sys.argv[1:]
    if not zips:
        raise SystemExit(__doc__)
    for z in zips:
        if not Path(z).exists():
            raise SystemExit(f"not found: {z}")
        task_id = Task.import_offline_session(session_folder_zip=z)
        print(f"[import] {z} -> task {task_id}")


if __name__ == "__main__":
    main()
