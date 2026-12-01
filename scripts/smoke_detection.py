#!/usr/bin/env python3
"""End-to-end smoke for the object-detection mode against real uvicorn.

Acceptance scenarios (the spec's detection clauses):

  1. With no published annotation version, creating a detection session is
     refused (409 no_published_annotations); /docs and /health stay up.
  2. An invalid full submission (out-of-bounds box + missing filenames) is
     rejected with 422 and the involved filenames; nothing is published.
  3. A valid full set is published as v1; detection session creation pins it;
     same seed/batch_size retries return the same session.
  4. Fetching a batch returns the PNGs plus boxes projected onto the actual
     crop window (recomputed independently here); the batch is marked with
     annotation_version=1 and a detections digest.
  5. Publishing v2 (renamed categories) makes same-parameter new sessions
     start at batch 0 on v2, while the v1 session keeps delivering v1 boxes
     for its prefetched/later batches.
  6. Invalid new annotations are rejected while the current version and the
     live v1 session keep working.
  7. Restart the process against the same SQLite + images: the explicitly
     v1-pinned session resumes at its cursor with byte- and box-identical
     batches; the service reports v2 as current.

Default mode provisions a fresh temp directory and spawns/stops uvicorn
itself (like smoke_e2e.py). With ``--base-url http://localhost:8000`` it
runs the non-restart walkthrough against an already running server (e.g.
``docker compose up --build``) using freshly published versions.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.batching import (  # noqa: E402
    CROP_SIZE,
    list_image_files,
    project_box_to_crop,
)


def wait_port(port: int, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise TimeoutError(f"server on port {port} did not come up")


def spawn_server(venv_python: str, image_dir: Path, db_path: Path,
                 port: int, build_delay: float) -> subprocess.Popen:
    env = os.environ.copy()
    env["IMAGE_DIR"] = str(image_dir)
    env["DB_PATH"] = str(db_path)
    env["BUILD_DELAY"] = str(build_delay)
    cmd = [
        venv_python, "-m", "uvicorn", "app.main:app",
        "--host", "127.0.0.1", "--port", str(port),
    ]
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    wait_port(port)
    return proc


def stop(proc: subprocess.Popen) -> str:
    proc.send_signal(signal.SIGINT)
    try:
        out, _ = proc.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    return out


def check(cond: bool, msg: str) -> None:
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        raise SystemExit(1)


def build_doc(image_dir: Path, seed: int, batch_size: int, category: str) -> dict:
    """Same deterministic crop plan as the engine (imported for geometry)."""
    from app.batching import _crop_rng, plan_batches, shuffled_order

    files = list_image_files(image_dir)
    names = [p.name for p in files]
    order = shuffled_order(len(files), seed)
    spans = plan_batches(len(files), batch_size)
    doc = {name: [] for name in names}
    for batch_idx, (start, end) in enumerate(spans):
        for index, file_idx in enumerate(order[start:end]):
            with Image.open(files[file_idx]) as im:
                width, height = im.size
            rng = _crop_rng(seed, batch_idx, index)
            left = rng.randrange(0, width - CROP_SIZE + 1)
            top = rng.randrange(0, height - CROP_SIZE + 1)
            doc[names[file_idx]] = [
                {"category": category, "x": left, "y": top,
                 "width": CROP_SIZE, "height": CROP_SIZE},
                {"category": "edge", "x": max(0, width - 12),
                 "y": max(0, height - 12), "width": 8, "height": 8},
            ]
    return doc


def expected_annotations(version_doc: dict, item: dict) -> list[dict]:
    from app.annotations import load_document

    pinned = load_document(json.dumps(version_doc))
    boxes = pinned[item["filename"]]
    out = []
    for box in boxes:
        det = project_box_to_crop(box, item["crop_left"], item["crop_top"])
        if det is not None:
            out.append({"category": det.category, "x": det.x, "y": det.y,
                        "width": det.width, "height": det.height})
    return out


def verify_batch_boxes(base: str, sid: str, version_row: dict,
                       expected_version: int, label: str) -> dict:
    r = httpx.get(f"{base}/sessions/{sid}/batches/next")
    check(r.status_code == 200, f"{label}: GET batch -> 200 ({r.status_code})")
    batch = r.json()
    check(batch["annotation_version"] == expected_version,
          f"{label}: batch marked annotation_version={expected_version} "
          f"(got {batch['annotation_version']})")
    check(batch["mode"] == "detection" and bool(batch["annotations_sha256"]),
          f"{label}: mode=detection and annotations_sha256 present")
    for item in batch["items"]:
        want = expected_annotations(version_row["annotations"], item)
        check(item["annotations"] == want,
              f"{label}: {item['filename']} projected boxes match independent "
              f"intersection ({len(item['annotations'])} boxes)")
        raw = base64.b64decode(item["png_base64"])
        check(hashlib.sha256(raw).hexdigest() == item["sha256"],
              f"{label}: {item['filename']} PNG bytes match sha256")
        cover = [b for b in item["annotations"] if b["category"].startswith(("v1", "v2"))]
        if cover:
            c = cover[0]
            check((c["x"], c["y"], c["width"], c["height"]) == (0, 0, 224, 224),
                  f"{label}: crop-cover box projects to full 224 crop")
    return batch


def run_spawn_scenario(args) -> None:
    work = Path(tempfile.mkdtemp(prefix="detect-smoke-"))
    image_dir = work / "samples"
    db_path = work / "progress.db"
    shutil.copytree(ROOT / "samples", image_dir)
    print(f"workdir: {work}")

    proc = spawn_server(args.python, image_dir, db_path, args.port, build_delay=0.2)
    base = f"http://127.0.0.1:{args.port}"
    signatures: dict | None = None
    sid1 = sid2 = None
    try:
        print("[1] docs/health; detection before any publish -> 409")
        check(httpx.get(f"{base}/docs").status_code == 200, "/docs served")
        h = httpx.get(f"{base}/health").json()
        check(h["status"] == "ok" and h["current_annotation_version"] is None,
              f"health reports no current version: {h.get('current_annotation_version')}")
        r = httpx.post(f"{base}/sessions", json={"seed": 42, "batch_size": 3, "mode": "detection"})
        check(r.status_code == 409 and r.json()["detail"]["error"] == "no_published_annotations",
              "detection session refused with 409 no_published_annotations")
        check(httpx.post(f"{base}/sessions", json={"seed": 42, "batch_size": 3}).status_code == 201,
              "plain crop session still creatable without annotations")

        print("[2] invalid annotation set -> 422 with filenames, nothing published")
        bad = {"annotations": {
            **{p.name: [] for p in list_image_files(image_dir)},
            "sample_00.png": [{"category": "bad", "x": 240, "y": 0, "width": 50, "height": 10}],
            "missing.png": [],
        }}
        v = httpx.post(f"{base}/annotations/validate", json=bad)
        check(v.status_code == 200 and v.json()["valid"] is False, "validate endpoint reports invalid")
        r = httpx.post(f"{base}/annotation-versions", json=bad)
        check(r.status_code == 422, f"publish invalid -> 422 (got {r.status_code})")
        body = r.json()
        involved = {e["filename"] for e in body["errors"]}
        check({"sample_00.png", "missing.png"} <= involved,
              f"422 names involved filenames: {sorted(involved)}")
        check(body["current_version"] is None, "current_version is null after rejection")
        check(httpx.get(f"{base}/annotation-versions").json()["versions"] == [],
              "no version published after invalid submission")

        print("[3] publish valid v1 and create pinned detection session")
        doc_v1 = build_doc(image_dir, 42, 3, "v1-cover")
        r = httpx.post(f"{base}/annotation-versions", json={"annotations": doc_v1, "note": "smoke v1"})
        check(r.status_code == 201, f"publish v1 -> 201 ({r.status_code})")
        v1 = r.json()
        check(v1["version"] == 1 and v1["file_count"] == 10 and v1["box_count"] == 20,
              f"v1 meta: version={v1['version']} files={v1['file_count']} boxes={v1['box_count']}")
        r = httpx.post(f"{base}/sessions", json={"seed": 42, "batch_size": 3, "mode": "detection"})
        check(r.status_code == 201, "detection session created")
        s1 = r.json()
        sid1 = s1["session_id"]
        check(s1["annotation_version"] == 1 and s1["total_batches"] == 4,
              "session pins annotation_version=1, 4 batches")
        r2 = httpx.post(f"{base}/sessions", json={"seed": 42, "batch_size": 3, "mode": "detection"})
        check(r2.json()["session_id"] == sid1 and r2.json()["created"] is False,
              "same version+seed+batch_size retries return the original session")

        print("[4] fetch batch 0 with cropped images + projected boxes")
        b0 = verify_batch_boxes(base, sid1, v1, 1, "batch0/v1")
        check(b0["batch_idx"] == 0 and len(b0["items"]) == 3, "batch 0 has 3 items")
        httpx.post(f"{base}/sessions/{sid1}/confirm", json={"batch_idx": 0})

        print("[5] fetch batch 1 (prefetched) and capture signature before version switch")
        b1 = verify_batch_boxes(base, sid1, v1, 1, "batch1/v1")
        check(b1["batch_idx"] == 1, "current batch is 1 after confirming 0")
        signatures = {
            "batch_sha256": b1["batch_sha256"],
            "det_sha": b1["annotations_sha256"],
            "items": [(i["filename"], i["sha256"], i["crop_left"], i["crop_top"], i["annotations"])
                      for i in b1["items"]],
        }

        print("[6] publish v2; same params -> new session from batch 0 on v2")
        doc_v2 = build_doc(image_dir, 42, 3, "v2-cover")
        v2 = httpx.post(f"{base}/annotation-versions", json={"annotations": doc_v2}).json()
        check(v2["version"] == 2, "v2 published")
        s2 = httpx.post(f"{base}/sessions", json={"seed": 42, "batch_size": 3, "mode": "detection"}).json()
        sid2 = s2["session_id"]
        check(sid2 != sid1 and s2["annotation_version"] == 2 and s2["next_batch"] == 0,
              "same parameters after version switch create a NEW session at batch 0 on v2")
        b20 = verify_batch_boxes(base, sid2, v2, 2, "batch0/v2")
        cats = {b["category"] for i in b20["items"] for b in i["annotations"]}
        check("v2-cover" in cats and not any(c.startswith("v1") for c in cats),
              f"new session batch carries v2 categories only: {sorted(cats)}")

        print("[7] explicit v1 retry returns old session; its batch 1 stays on v1")
        s1b = httpx.post(f"{base}/sessions",
                          json={"seed": 42, "batch_size": 3, "mode": "detection",
                                "annotation_version": 1}).json()
        check(s1b["session_id"] == sid1 and s1b["next_batch"] == 1,
              "explicit v1 pin resolves to the original session at cursor 1")
        b1again = httpx.get(f"{base}/sessions/{sid1}/batches/next").json()
        sig_again = [(i["filename"], i["sha256"], i["crop_left"], i["crop_top"], i["annotations"])
                     for i in b1again["items"]]
        check(sig_again == signatures["items"]
              and b1again["batch_sha256"] == signatures["batch_sha256"]
              and b1again["annotations_sha256"] == signatures["det_sha"],
              "v1 session's batch 1 identical after v2 publish (version pinning)")

        print("[8] invalid new annotation rejected; current v2 and v1 session unaffected")
        r = httpx.post(f"{base}/annotation-versions", json=bad)
        check(r.status_code == 422 and r.json()["current_version"] == 2,
              "invalid submission keeps current version v2")
        check(httpx.get(f"{base}/annotations/current").json()["version"] == 2,
              "/annotations/current still v2")
        check(httpx.get(f"{base}/sessions/{sid1}").json()["annotation_version"] == 1,
              "v1 session detail still pinned to 1")
    finally:
        log1 = stop(proc)

    print("[9] restart server against same SQLite + samples")
    proc = spawn_server(args.python, image_dir, db_path, args.port, build_delay=0.0)
    base = f"http://127.0.0.1:{args.port}"
    try:
        h = httpx.get(f"{base}/health").json()
        check(h["current_annotation_version"] == 2, "after restart health reports current v2")
        s1r = httpx.post(f"{base}/sessions",
                         json={"seed": 42, "batch_size": 3, "mode": "detection",
                               "annotation_version": 1}).json()
        check(s1r["session_id"] == sid1 and s1r["next_batch"] == 1,
              "restart: v1 session restored at first unconfirmed batch (1)")
        b1r = httpx.get(f"{base}/sessions/{sid1}/batches/next").json()
        sig_r = [(i["filename"], i["sha256"], i["crop_left"], i["crop_top"], i["annotations"])
                 for i in b1r["items"]]
        check(b1r["batch_idx"] == 1 and b1r["annotation_version"] == 1,
              "restarted v1 session delivers batch 1 marked v1")
        check(sig_r == signatures["items"]
              and b1r["batch_sha256"] == signatures["batch_sha256"]
              and b1r["annotations_sha256"] == signatures["det_sha"],
              "restart: images, crops and projected boxes byte/value-identical")

        print("[10] confirm through the rest of the v1 session -> 409 end")
        httpx.post(f"{base}/sessions/{sid1}/confirm", json={"batch_idx": 1})
        for idx in (2, 3):
            rr = httpx.get(f"{base}/sessions/{sid1}/batches/next")
            check(rr.status_code == 200 and rr.json()["batch_idx"] == idx
                  and rr.json()["annotation_version"] == 1,
                  f"post-restart delivery of batch {idx} on pinned v1")
            cr = httpx.post(f"{base}/sessions/{sid1}/confirm", json={"batch_idx": idx})
            check(cr.status_code == 200, f"confirm batch {idx} after restart")
        check(httpx.get(f"{base}/sessions/{sid1}/batches/next").status_code == 409,
              "v1 session fully confirmed -> 409")

        print("[11] alias routes and version listing")
        check(httpx.get(f"{base}/annotations").json()["current_version"] == 2,
              "GET /annotations alias lists versions")
        r = httpx.post(f"{base}/annotations", json={"annotations": doc_v2})
        # Same content is allowed as a new publish (immutable version rows).
        check(r.status_code == 201 and r.json()["version"] == 3,
              "POST /annotations alias publishes a new version")
    finally:
        log2 = stop(proc)

    (work / "server1.log").write_text(log1)
    (work / "server2.log").write_text(log2)
    print(f"\nALL DETECTION SMOKE CHECKS PASSED (artifacts in {work})")


def run_base_url_scenario(base: str) -> None:
    """Walkthrough against an external server (e.g. docker compose).

    Uses a freshly published version so it is safe to run against a
    long-lived volume.
    """
    print(f"targeting external server {base}")
    check(httpx.get(f"{base}/docs").status_code == 200, "/docs served")
    image_dir = ROOT / "samples"
    doc = build_doc(image_dir, 42, 3, "demo-cover")
    r = httpx.post(f"{base}/annotation-versions", json={"annotations": doc})
    check(r.status_code == 201, f"publish demo version -> {r.status_code}")
    version = r.json()
    v = version["version"]
    print(f"  published annotation version v{v} ({version['box_count']} boxes)")
    s = httpx.post(f"{base}/sessions",
                   json={"seed": 42, "batch_size": 3, "mode": "detection",
                         "annotation_version": v}).json()
    sid = s["session_id"]
    check(s["annotation_version"] == v, f"session {sid} pinned to v{v}")
    verify_batch_boxes(base, sid, version, v, "demo batch")
    bad = {"annotations": {"sample_00.png": [
        {"category": "bad", "x": 0, "y": 0, "width": 99999, "height": 1}]}}
    before = httpx.get(f"{base}/annotation-versions").json()["current_version"]
    rr = httpx.post(f"{base}/annotation-versions", json=bad)
    check(rr.status_code == 422 and any(e["filename"] == "sample_00.png" for e in rr.json()["errors"]),
          "invalid annotations rejected with filename")
    after = httpx.get(f"{base}/annotation-versions").json()["current_version"]
    check(before == after, f"current version unchanged after rejection (v{after})")
    print("\nDETECTION DEMO AGAINST EXTERNAL SERVER PASSED")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=str(ROOT / ".venv" / "bin" / "python"))
    parser.add_argument("--port", type=int, default=8078)
    parser.add_argument("--base-url", default=None,
                        help="Run against an already running server instead of spawning one")
    args = parser.parse_args()
    if args.base_url:
        run_base_url_scenario(args.base_url.rstrip("/"))
    else:
        run_spawn_scenario(args)


if __name__ == "__main__":
    main()
