"""Tests for the object-detection mode: annotation versions, validation,
crop-box projection, version pinning, version switching and restart resume.
"""

from __future__ import annotations

import base64
import shutil
from pathlib import Path

import pytest
from PIL import Image
from starlette.testclient import TestClient

from app.annotations import parse_submission_lenient, validate_document
from app.batching import (
    CROP_SIZE,
    _crop_rng,
    build_batch,
    list_image_files,
    plan_batches,
    project_box_to_crop,
    shuffled_order,
    AnnotationBox,
)


# ------------------------------------------------------------------ fixtures

@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    samples = tmp_path / "samples"
    shutil.copytree(Path(__file__).resolve().parent.parent / "samples", samples)
    db = tmp_path / "progress.db"
    monkeypatch.setenv("IMAGE_DIR", str(samples))
    monkeypatch.setenv("DB_PATH", str(db))
    return samples, db


@pytest.fixture()
def client(env):
    import importlib

    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as c:
        yield c


@pytest.fixture()
def sample_dir(tmp_path: Path) -> Path:
    dst = tmp_path / "samples"
    shutil.copytree(Path(__file__).resolve().parent.parent / "samples", dst)
    return dst


def _all_empty_doc(samples: Path) -> dict[str, list[AnnotationBox]]:
    return {p.name: [] for p in list_image_files(samples)}


# --------------------------------------------------------------- pure units

def test_project_box_to_crop_intersection_math():
    left, top, S = 50, 60, CROP_SIZE

    # Box exactly equals the crop window -> full crop coordinates.
    det = project_box_to_crop(AnnotationBox("a", left, top, S, S), left, top)
    assert det is not None and (det.x, det.y, det.width, det.height) == (0, 0, S, S)

    # Top-left original box partially inside the window.
    det = project_box_to_crop(AnnotationBox("a", 0, 0, 100, 100), left, top)
    assert det is not None
    assert (det.x, det.y, det.width, det.height) == (0, 0, 50, 40)

    # Box fully inside the window keeps its relative offset.
    det = project_box_to_crop(AnnotationBox("a", left + 10, top + 20, 30, 40), left, top)
    assert det is not None
    assert (det.x, det.y, det.width, det.height) == (10, 20, 30, 40)

    # Completely outside to the right.
    assert project_box_to_crop(AnnotationBox("a", left + S + 10, top, 10, 10), left, top) is None
    # Edge touch at the left boundary -> zero-area overlap -> dropped.
    assert project_box_to_crop(AnnotationBox("a", left - 10, top, 10, 10), left, top) is None
    # Edge touch at the right boundary -> dropped.
    assert project_box_to_crop(AnnotationBox("a", left + S, top, 10, 10), left, top) is None
    # Edge touch at top/bottom likewise.
    assert project_box_to_crop(AnnotationBox("a", left, top - 10, 10, 10), left, top) is None
    assert project_box_to_crop(AnnotationBox("a", left, top + S, 10, 10), left, top) is None


def test_valid_full_set_with_empty_negatives(sample_dir: Path):
    doc = _all_empty_doc(sample_dir)
    report = validate_document(doc, sample_dir)
    assert report.valid and report.errors == []
    assert report.file_count == 10 and report.box_count == 0


def test_validation_reports_every_involved_filename(sample_dir: Path):
    names = [p.name for p in list_image_files(sample_dir)]
    doc = _all_empty_doc(sample_dir)
    del doc[names[0]]  # missing annotation list for sample_00.png
    doc["ghost.png"] = [AnnotationBox("x", 0, 0, 10, 10)]  # extra filename

    # sample_01.png is 320x336: box beyond the right edge and w <= 0.
    doc[names[1]] = [
        AnnotationBox("cat", 200, 0, 200, 10),   # x+w=400 > 320
        AnnotationBox("dog", 10, 10, 0, 20),     # width zero
        AnnotationBox("dog", 10, 10, 20, -3),    # negative height
        AnnotationBox("", 10, 10, 20, 20),       # empty category
        AnnotationBox("cat", -5, 10, 10, 10),    # negative x
    ]

    report = validate_document(doc, sample_dir)
    assert not report.valid
    assert report.missing == [names[0]]
    assert report.extra == ["ghost.png"]
    by_name = {e["filename"]: e["issues"] for e in report.errors}
    assert names[0] in by_name and "missing annotation list" in by_name[names[0]][0]
    assert "ghost.png" in by_name
    issues = " | ".join(by_name[names[1]])
    assert "exceeds image width 320" in issues
    assert "width must be > 0" in issues
    assert "height must be > 0" in issues
    assert "category" in issues and "x must be >= 0" in issues


def test_parse_tolerates_alternative_shapes(sample_dir: Path):
    body = {
        "sample_00.png": [
            {"label": "cat", "bbox": [1, 2, 30, 40]},
            {"category": "dog", "x1": 0, "y1": 0, "x2": 50, "y2": 60},
        ]
    }
    doc, errors = parse_submission_lenient(body)
    assert errors == []
    assert doc["sample_00.png"][0] == AnnotationBox("cat", 1, 2, 30, 40)
    assert doc["sample_00.png"][1] == AnnotationBox("dog", 0, 0, 50, 60)

    wrapped = {"annotations": {"sample_01.png": [{"class": "bird", "x": 1, "y": 2, "width": 3, "height": 4}]}}
    doc2, errors2 = parse_submission_lenient(wrapped)
    assert errors2 == []
    assert doc2["sample_01.png"][0].category == "bird"

    # Integer class ids (and category_id / class_id aliases) are preserved.
    int_body = {"annotations": {
        "sample_00.png": [
            {"category_id": 7, "x": 1, "y": 2, "width": 30, "height": 40},
            {"class_id": 9, "x": 0, "y": 0, "width": 10, "height": 10},
        ],
    }}
    doc3, errors3 = parse_submission_lenient(int_body)
    assert errors3 == []
    assert doc3["sample_00.png"][0].category == 7
    assert doc3["sample_00.png"][1].category == 9
    # Projection keeps the original category value type.
    det = project_box_to_crop(doc3["sample_00.png"][0], 1, 2)
    assert det is not None and det.category == 7 and isinstance(det.category, int)


# ------------------------------------------------------------ HTTP flow tests

def _publish(client: TestClient, doc: dict, status: int = 201):
    r = client.post("/annotation-versions", json={"annotations": doc})
    assert r.status_code == status, r.text
    return r.json()


def _tailored_doc(samples: Path, seed: int = 42, batch_size: int = 3,
                  category: str = "cover") -> dict:
    """Build a fully valid doc giving every image a box equal to the
    deterministic crop window of the batch/slot it lands in (so each item's
    cover box projects to the whole 224x224 crop), plus a small corner box.
    """
    files = list_image_files(samples)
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
                {"category": "corner", "x": max(0, width - 12),
                 "y": max(0, height - 12), "width": 8, "height": 8},
            ]
    return doc


def test_detection_session_refused_without_published_version(client: TestClient):
    r = client.post("/sessions", json={"seed": 1, "batch_size": 2, "mode": "detection"})
    assert r.status_code == 409
    assert r.json()["detail"]["error"] == "no_published_annotations"

    # The legacy crop mode keeps working with no annotations at all.
    r = client.post("/sessions", json={"seed": 1, "batch_size": 2})
    assert r.status_code == 201
    body = r.json()
    assert body["mode"] == "crop" and body["annotation_version"] is None


def test_validate_endpoint_does_not_publish(client: TestClient):
    bad = {"annotations": {"sample_00.png": [
        {"category": "x", "x": 999, "y": 0, "width": 10, "height": 10}]}}
    r = client.post("/annotations/validate", json=bad)
    assert r.status_code == 200
    report = r.json()
    assert report["valid"] is False
    assert any(e["filename"] == "sample_00.png" for e in report["errors"])
    assert client.get("/annotation-versions").json()["versions"] == []


def test_publish_invalid_reports_files_and_keeps_no_version(client: TestClient):
    bad = {"annotations": {
        "sample_00.png": [{"category": "x", "x": 200, "y": 0, "width": 100, "height": 10}],
        "ghost.png": [],
    }}
    r = client.post("/annotation-versions", json=bad)
    assert r.status_code == 422
    body = r.json()
    involved = {e["filename"] for e in body["errors"]}
    assert {"sample_00.png", "ghost.png"} <= involved
    assert body["current_version"] is None
    assert client.get("/annotation-versions").json()["current_version"] is None
    # Alias path behaves the same.
    assert client.post("/annotations", json=bad).status_code == 422


def test_detection_batch_returns_projected_boxes_marked_with_version(
    env, client: TestClient
):
    samples, _ = env
    doc = _tailored_doc(samples)
    version = _publish(client, doc)
    assert version["version"] == 1 and version["file_count"] == 10
    cur = client.get("/annotations/current").json()
    assert cur["version"] == 1 and set(cur["annotations"]) == {p.name for p in list_image_files(samples)}

    r = client.post("/sessions", json={"seed": 42, "batch_size": 3, "mode": "detection"})
    assert r.status_code == 201, r.text
    sess = r.json()
    sid = sess["session_id"]
    assert sess["mode"] == "detection" and sess["annotation_version"] == 1
    assert sess["total_batches"] == 4

    # Same version + same seed/size retries the original session.
    again = client.post("/sessions", json={"seed": 42, "batch_size": 3, "mode": "detection"}).json()
    assert again["session_id"] == sid and again["created"] is False

    b = client.get(f"/sessions/{sid}/batches/next")
    assert b.status_code == 200, b.text
    batch = b.json()
    assert batch["batch_idx"] == 0
    assert batch["mode"] == "detection"
    assert batch["annotation_version"] == 1
    assert batch["annotations_sha256"]

    published = cur["annotations"]
    # Cross-check against a direct deterministic engine build with the pinned doc.
    parsed, parse_errors = parse_submission_lenient({"annotations": published})
    assert parse_errors == []
    direct = build_batch(samples, seed=42, batch_size=3, batch_idx=0, annotations=parsed)
    assert direct.sha256 == batch["batch_sha256"]
    assert direct.detections_sha256 == batch["annotations_sha256"]

    for item, direct_item in zip(batch["items"], direct.items):
        assert item["filename"] == direct_item.filename
        assert item["crop_left"] == direct_item.left and item["crop_top"] == direct_item.top
        expected = [
            {"category": d.category, "x": d.x, "y": d.y,
             "width": d.width, "height": d.height}
            for d in direct_item.detections
        ]
        assert item["annotations"] == expected
        # Every returned box is inside the 224 crop and has positive area.
        for box in item["annotations"]:
            assert 0 <= box["x"] < CROP_SIZE and 0 <= box["y"] < CROP_SIZE
            assert box["width"] > 0 and box["height"] > 0
            assert box["x"] + box["width"] <= CROP_SIZE
            assert box["y"] + box["height"] <= CROP_SIZE
        # The crop-cover box projects to the whole crop.
        if any(b["category"] == "cover" for b in item["annotations"]):
            cover = next(b for b in item["annotations"] if b["category"] == "cover")
            assert (cover["x"], cover["y"], cover["width"], cover["height"]) == (0, 0, 224, 224)
        # PNG payload is still a valid PNG.
        raw = base64.b64decode(item["png_base64"])
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"


def test_invalid_new_annotation_keeps_current_version_and_training_continues(
    env, client: TestClient
):
    samples, _ = env
    _publish(client, _tailored_doc(samples, category="v1"))
    sess = client.post(
        "/sessions", json={"seed": 7, "batch_size": 2, "mode": "detection"}
    ).json()
    sid = sess["session_id"]
    assert sess["annotation_version"] == 1

    # Training fetches and confirms batch 0 while the current version is v1.
    b0 = client.get(f"/sessions/{sid}/batches/next").json()
    assert b0["annotation_version"] == 1
    assert client.post(f"/sessions/{sid}/confirm", json={"batch_idx": 0}).status_code == 200

    # An annotator submits a broken new set: it must be rejected with names,
    # and validation must not disturb the live version or the session.
    broken = {"annotations": {
        **{p.name: [] for p in list_image_files(samples)},
        "sample_04.png": [{"category": "bad", "x": 0, "y": 0, "width": 9999, "height": 10}],
    }}
    r = client.post("/annotation-versions", json=broken)
    assert r.status_code == 422
    body = r.json()
    assert body["current_version"] == 1
    assert any(e["filename"] == "sample_04.png" for e in body["errors"])

    assert client.get("/annotations/current").json()["version"] == 1
    detail = client.get(f"/sessions/{sid}").json()
    assert detail["annotation_version"] == 1 and detail["next_batch"] == 1

    # Training can still fetch and confirm the next batch on v1.
    b1 = client.get(f"/sessions/{sid}/batches/next")
    assert b1.status_code == 200 and b1.json()["batch_idx"] == 1
    assert b1.json()["annotation_version"] == 1
    assert client.post(f"/sessions/{sid}/confirm", json={"batch_idx": 1}).status_code == 200


def test_version_switch_new_session_starts_at_zero_old_session_pinned(
    env, client: TestClient
):
    samples, _ = env
    _publish(client, _tailored_doc(samples, seed=7, batch_size=2, category="v1"))
    s1 = client.post(
        "/sessions", json={"seed": 7, "batch_size": 2, "mode": "detection"}
    ).json()
    sid1 = s1["session_id"]
    assert s1["annotation_version"] == 1

    b0 = client.get(f"/sessions/{sid1}/batches/next").json()
    assert b0["batch_idx"] == 0 and b0["annotation_version"] == 1
    client.post(f"/sessions/{sid1}/confirm", json={"batch_idx": 0})
    b1 = client.get(f"/sessions/{sid1}/batches/next").json()
    v1_b1_sig = [
        (i["filename"], i["crop_left"], i["crop_top"], i["annotations"])
        for i in b1["items"]
    ]
    assert b1["annotation_version"] == 1

    # Publish version 2 with renamed categories.
    doc_v2 = _tailored_doc(samples, seed=7, batch_size=2, category="v2-cover")
    v2 = _publish(client, doc_v2)
    assert v2["version"] == 2

    # Same parameters, implicit current version -> a NEW session from batch 0.
    s2 = client.post(
        "/sessions", json={"seed": 7, "batch_size": 2, "mode": "detection"}
    ).json()
    assert s2["session_id"] != sid1
    assert s2["annotation_version"] == 2 and s2["next_batch"] == 0 and s2["created"] is True
    b2_0 = client.get(f"/sessions/{s2['session_id']}/batches/next").json()
    assert b2_0["batch_idx"] == 0 and b2_0["annotation_version"] == 2
    cats = {b["category"] for item in b2_0["items"] for b in item["annotations"]}
    assert "v2-cover" in cats and "v1" not in " ".join(cats)

    # Explicitly pinning v1 with the same parameters retries the ORIGINAL
    # session (with its cursor at 1), not a fresh one.
    s1_retry = client.post(
        "/sessions",
        json={"seed": 7, "batch_size": 2, "mode": "detection", "annotation_version": 1},
    ).json()
    assert s1_retry["session_id"] == sid1 and s1_retry["next_batch"] == 1

    # The old session's next batch still uses v1 boxes (including the batch
    # that was prefetched before the version switch).
    b1_again = client.get(f"/sessions/{sid1}/batches/next").json()
    assert b1_again["annotation_version"] == 1
    assert [
        (i["filename"], i["crop_left"], i["crop_top"], i["annotations"])
        for i in b1_again["items"]
    ] == v1_b1_sig

    # Unknown explicit version -> 404.
    r = client.post(
        "/sessions",
        json={"seed": 7, "batch_size": 2, "mode": "detection", "annotation_version": 99},
    )
    assert r.status_code == 404 and r.json()["detail"]["error"] == "unknown_annotation_version"

    # Tolerant flag shape {"detection": true} works too.
    r = client.post("/sessions", json={"seed": 9, "batch_size": 2, "detection": True})
    assert r.status_code == 201 and r.json()["mode"] == "detection"


def test_detection_restart_resumes_with_pinned_version_and_identical_boxes(
    env, client: TestClient
):
    samples, db = env
    _publish(client, _tailored_doc(samples, seed=123, batch_size=4, category="v1"))
    sess = client.post(
        "/sessions",
        json={"seed": 123, "batch_size": 4, "mode": "detection", "annotation_version": 1},
    ).json()
    sid = sess["session_id"]
    client.get(f"/sessions/{sid}/batches/next")
    client.post(f"/sessions/{sid}/confirm", json={"batch_idx": 0})
    pending = client.get(f"/sessions/{sid}/batches/next").json()
    assert pending["batch_idx"] == 1
    captured = {
        "batch_sha256": pending["batch_sha256"],
        "det_sha": pending["annotations_sha256"],
        "items": [
            (i["filename"], i["sha256"], i["crop_left"], i["crop_top"], i["annotations"])
            for i in pending["items"]
        ],
    }

    # Publish v2 before restart; the restarted v1 session must stay on v1.
    _publish(client, _tailored_doc(samples, seed=123, batch_size=4, category="v2"), )

    # Simulate process restart: shut the TestClient lifespan and rebuild the app.
    client.__exit__(None, None, None)
    import importlib

    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as client2:
        # Explicit v1 pin resolves to the same session at cursor 1.
        sess2 = client2.post(
            "/sessions",
            json={"seed": 123, "batch_size": 4, "mode": "detection", "annotation_version": 1},
        ).json()
        assert sess2["session_id"] == sid and sess2["next_batch"] == 1
        assert sess2["annotation_version"] == 1

        again = client2.get(f"/sessions/{sid}/batches/next").json()
        assert again["batch_idx"] == 1
        assert again["annotation_version"] == 1
        assert again["batch_sha256"] == captured["batch_sha256"]
        assert again["annotations_sha256"] == captured["det_sha"]
        rebuilt = [
            (i["filename"], i["sha256"], i["crop_left"], i["crop_top"], i["annotations"])
            for i in again["items"]
        ]
        assert rebuilt == captured["items"]

        # A new implicit-current session after restart pins v2 and starts at 0.
        cur = client2.post(
            "/sessions", json={"seed": 123, "batch_size": 4, "mode": "detection"}
        ).json()
        assert cur["annotation_version"] == 2 and cur["next_batch"] == 0
        b0 = client2.get(f"/sessions/{cur['session_id']}/batches/next").json()
        assert b0["annotation_version"] == 2
        cats = {b["category"] for i in b0["items"] for b in i["annotations"]}
        assert "v2" in " ".join(cats)


def test_crop_session_batch_has_empty_annotations(env, client: TestClient):
    # Even with published annotations present, plain crop sessions stay clean.
    samples, _ = env
    _publish(client, _tailored_doc(samples))
    sess = client.post("/sessions", json={"seed": 42, "batch_size": 3}).json()
    assert sess["mode"] == "crop" and sess["annotation_version"] is None
    b = client.get(f"/sessions/{sess['session_id']}/batches/next").json()
    assert b["mode"] == "crop" and b["annotation_version"] is None
    assert b["annotations_sha256"] is None
    assert all(i["annotations"] == [] for i in b["items"])


def test_integer_category_round_trips_through_http(env, client: TestClient):
    samples, _ = env
    names = [p.name for p in list_image_files(samples)]
    doc = {name: [] for name in names}
    # Put an integer-class box fully inside the deterministic batch-0 crop of
    # the first slot image, computed via the engine RNG.
    files = list_image_files(samples)
    order = shuffled_order(len(files), 42)
    file_idx = order[0]
    with Image.open(files[file_idx]) as im:
        width, height = im.size
    rng = _crop_rng(42, 0, 0)
    left = rng.randrange(0, width - CROP_SIZE + 1)
    top = rng.randrange(0, height - CROP_SIZE + 1)
    doc[names[file_idx]] = [
        {"category": 3, "x": left + 10, "y": top + 10, "width": 50, "height": 60}
    ]
    _publish(client, doc)
    sess = client.post(
        "/sessions", json={"seed": 42, "batch_size": 3, "mode": "detection"}
    ).json()
    batch = client.get(f"/sessions/{sess['session_id']}/batches/next").json()
    target = next(i for i in batch["items"] if i["filename"] == names[file_idx])
    assert target["annotations"] == [
        {"category": 3, "x": 10, "y": 10, "width": 50, "height": 60}
    ]


def test_openapi_documents_annotation_endpoints(client: TestClient):
    spec = client.get("/openapi.json").json()
    for path in (
        "/annotation-versions",
        "/annotation-versions/{version}",
        "/annotations/validate",
        "/annotations/current",
        "/sessions",
        "/sessions/{session_id}/batches/next",
    ):
        assert path in spec["paths"], path
    assert client.get("/docs").status_code == 200
    # Root redirects to the interactive docs.
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"].endswith("/docs")
