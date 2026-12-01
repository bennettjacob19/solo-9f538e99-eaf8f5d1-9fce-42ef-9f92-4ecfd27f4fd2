"""FastAPI application: training batch loading service.

Two batch modes share the same deterministic engine and confirmation
semantics:

* ``crop`` (default, original behaviour): seed + batch size -> shuffled,
  randomly 224x224-cropped PNG batches.
* ``detection``: the session pins a **published annotation version**. Each
  batch item carries the cropped PNG plus the annotation boxes intersected
  with the actual crop window and converted to crop coordinates, with the
  category and the batch's ``annotation_version``.

Endpoints (interactive docs at GET /docs):

  Annotation versions (annotator workflow)
  ----------------------------------------
  POST /annotations/validate        validate a full filename-keyed set
                                    (no storage, current version untouched)
  POST /annotation-versions          validate + publish the next immutable
                                    version; invalid sets return 422 and the
                                    involved filenames, current stays live
  GET  /annotation-versions         list published versions
  GET  /annotation-versions/{v}     one version's metadata + full document
  GET  /annotations/current         the currently published version detail

  Sessions / batches (training workflow)
  --------------------------------------
  POST /sessions                   {"seed", "batch_size", "mode",
                                    "annotation_version?"}; detection sessions
                                    pin the current (or given) version and are
                                    refused with 409 when none is published
  GET  /sessions                    list sessions and their progress
  GET  /sessions/{id}              session detail (next_batch = first open)
  GET  /sessions/{id}/batches/next fetch the next unconfirmed batch (blocks
                                    until prepared; later batches wait behind)
  POST /sessions/{id}/confirm      confirm after the checkpoint is written
  GET  /sessions/{id}/debug        inspect worker/prefetch state
  GET  /health                     liveness probe
"""

from __future__ import annotations

import base64
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .annotations import AnnotationFormatError, AnnotationValidationError
from .batching import BadImageError
from .db import Store
from .prefetch import (
    ManifestMismatchError,
    NoPublishedAnnotationsError,
    PrefetchManager,
    UnknownAnnotationVersionError,
)

IMAGE_DIR = Path(os.environ.get("IMAGE_DIR", "/data/samples"))
DB_PATH = Path(os.environ.get("DB_PATH", "/data/progress.db"))
# Test-only hook: seconds of artificial work per batch build.
BUILD_DELAY = float(os.environ.get("BUILD_DELAY", "0"))

# A ready-to-paste payload shown in /docs. The canonical contract is
# {"annotations": {filename: [box, ...]}}; boxes use original-image pixels
# with x/y top-left and positive width/height. Negative samples -> [].
EXAMPLE_ANNOTATIONS: dict[str, Any] = {
    "note": "示例整套标注：每个样例文件名一条；负样本为空列表",
    "annotations": {
        "sample_00.png": [
            {"category": "block", "x": 24, "y": 24, "width": 96, "height": 96},
            {"category": "block", "x": 150, "y": 180, "width": 80, "height": 64},
        ],
        "sample_01.png": [
            {"category": "stripe", "x": 10, "y": 200, "width": 200, "height": 40}
        ],
        "sample_02.png": [],
        "sample_03.png": [
            {"category": "block", "x": 40, "y": 40, "width": 120, "height": 120}
        ],
        "sample_04.png": [
            {"category": "block", "x": 300, "y": 200, "width": 120, "height": 120}
        ],
        "sample_05.png": [],
        "sample_06.png": [
            {"category": "stripe", "x": 0, "y": 0, "width": 288, "height": 32}
        ],
        "sample_07.png": [
            {"category": "block", "x": 200, "y": 120, "width": 160, "height": 120}
        ],
        "sample_08.png": [
            {"category": "block", "x": 60, "y": 300, "width": 150, "height": 120}
        ],
        "sample_09.png": [
            {"category": "stripe", "x": 100, "y": 300, "width": 200, "height": 60}
        ],
    },
}


class SessionCreate(BaseModel):
    model_config = ConfigDict(extra="allow")

    seed: int = Field(..., description="Random seed; fixes shuffle order and crop boxes")
    batch_size: int = Field(..., gt=0, description="Number of images per batch")
    mode: Literal["crop", "detection"] = Field(
        "crop",
        description=(
            '"crop" = 纯裁切批次（默认，与旧版一致）；'
            '"detection" = 目标检测模式，批次同时返回裁切图与裁后坐标标注框'
        ),
    )
    annotation_version: int | None = Field(
        None,
        ge=1,
        description=(
            "仅 detection 模式：固定要使用的已发布标注版本；"
            "省略时固定当前最新发布版。会话创建后不可更改。"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        """Accept common alternative client shapes.

        ``{"detection": true}`` / ``{"task": "detection"}`` select detection
        mode, and ``version`` is accepted as an alias for
        ``annotation_version``. The canonical contract remains
        ``mode`` + ``annotation_version``.
        """
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if out.get("mode") is None:
            if out.get("detection") is True or out.get("detect") is True:
                out["mode"] = "detection"
            elif str(out.get("task", "")).lower() == "detection":
                out["mode"] = "detection"
            elif str(out.get("task_type", "")).lower() == "detection":
                out["mode"] = "detection"
            elif str(out.get("modality", "")).lower() == "detection":
                out["mode"] = "detection"
        if out.get("annotation_version") is None and out.get("version") is not None:
            out["annotation_version"] = out["version"]
        return out


class DetectionBoxOut(BaseModel):
    category: str | int = Field(..., description="类别名（字符串）或整数类别 id")
    x: int = Field(..., description="裁后坐标：框左上角 x（相对 224×224 裁窗）")
    y: int = Field(..., description="裁后坐标：框左上角 y")
    width: int = Field(..., description="与裁窗重叠部分的宽度（像素）")
    height: int = Field(..., description="与裁窗重叠部分的高度（像素）")


class BatchItemOut(BaseModel):
    filename: str
    width: int
    height: int
    crop_left: int
    crop_top: int
    crop_size: int
    sha256: str
    content_type: str
    # Base64 keeps the JSON contract self-contained; training side decodes it.
    png_base64: str
    # Detection mode only: boxes projected onto this item's crop window.
    # Empty for crop sessions, negative samples, or boxes outside the crop.
    annotations: list[DetectionBoxOut] = Field(default_factory=list)


class BatchOut(BaseModel):
    session_id: str
    batch_idx: int
    next_batch: int
    total_batches: int
    mode: str
    annotation_version: int | None = Field(
        None, description="本批次使用的标注版本（detection 模式）"
    )
    annotations_sha256: str | None = Field(
        None, description="本批全部裁后框的确定性摘要，便于训练端比对"
    )
    items: list[BatchItemOut]
    batch_sha256: str


class ConfirmIn(BaseModel):
    batch_idx: int = Field(..., ge=0)


class ConfirmOut(BaseModel):
    session_id: str
    batch_idx: int
    status: str  # ok | duplicate | gap
    next_batch: int
    total_batches: int
    detail: str


class AnnotationBoxOut(BaseModel):
    category: str | int
    x: int
    y: int
    width: int
    height: int


class AnnotationVersionMetaOut(BaseModel):
    version: int
    content_sha256: str
    file_count: int
    box_count: int
    note: str | None = None
    created_at: str


class AnnotationVersionDetailOut(AnnotationVersionMetaOut):
    annotations: dict[str, list[AnnotationBoxOut]]


manager: PrefetchManager | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global manager
    store = Store(DB_PATH)
    manager = PrefetchManager(store, IMAGE_DIR, build_delay=BUILD_DELAY)
    try:
        manager.restore()
    except ManifestMismatchError as exc:
        # Refuse to start: rebuilding against a changed image set would
        # silently break the byte-identical resume guarantee.
        store.close()
        raise RuntimeError(
            f"{exc} — restore the original sample set or start with a fresh "
            f"DB_PATH (database: {DB_PATH})"
        ) from exc
    yield
    manager.shutdown()
    store.close()


app = FastAPI(
    title="Training Batch Loading Service — Detection Mode",
    version="1.1.0",
    description=(
        "Deterministic, checkpoint-aware batch delivery with an optional "
        "object-detection mode. Annotators submit complete filename-keyed "
        "annotation sets; valid submissions become immutable published "
        "versions. Detection sessions pin a version at creation and every "
        "batch returns the cropped PNG together with boxes projected into "
        "crop coordinates. Progress survives restarts."
    ),
    lifespan=lifespan,
    openapi_tags=[
        {"name": "annotations", "description": "标注提交、校验与发布版本管理"},
        {"name": "sessions", "description": "训练会话、取批与确认"},
        {"name": "system", "description": "健康检查与文档"},
    ],
)


def _mgr() -> PrefetchManager:
    assert manager is not None
    return manager


def _version_meta(row: Any) -> dict[str, Any]:
    return {
        "version": row["version"],
        "content_sha256": row["content_sha256"],
        "file_count": row["file_count"],
        "box_count": row["box_count"],
        "note": row["note"],
        "created_at": row["created_at"],
    }


def _version_detail(row: Any) -> dict[str, Any]:
    import json

    detail = _version_meta(row)
    detail["annotations"] = json.loads(row["document"])
    return detail


def _annotation_error_response(exc: AnnotationValidationError) -> JSONResponse:
    current = _mgr().latest_annotation_version()
    current_version = int(current["version"]) if current is not None else None
    return JSONResponse(
        status_code=422,
        content=exc.report.response_body(current_version=current_version),
    )


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["system"])
def health() -> dict:
    current = _mgr().latest_annotation_version()
    return {
        "status": "ok",
        "image_dir": str(IMAGE_DIR),
        "db": str(DB_PATH),
        "current_annotation_version": int(current["version"]) if current else None,
    }


# ----------------------------------------------------------- annotations API

_ANNOTATION_BODY = Body(
    ...,
    examples={
        "canonical": {
            "summary": "整套标注（标准格式，可直接粘贴）",
            "value": EXAMPLE_ANNOTATIONS,
        }
    },
    description=(
        "整套标注 JSON：顶层 `annotations` 以样例文件名（basename）为键，"
        "值为框列表；每个框含 `category` 与原图像素边界 "
        "`x,y,width,height`（x/y 为左上角，宽高必须为正且不越界）。"
        "负样本提交空列表 `[]`。也接受裸映射 "
        "`{\"sample_00.png\": [...]}`。"
    ),
)


@app.post("/annotations/validate", tags=["annotations"])
def validate_annotations(body: dict = _ANNOTATION_BODY) -> dict:
    """Validate a full annotation set without publishing it.

    Returns ``valid=true`` with counts, or ``valid=false`` with per-filename
    issues. The current published version is never affected.
    """
    try:
        report = _mgr().validate_annotations(body)
    except AnnotationFormatError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    current = _mgr().latest_annotation_version()
    out = report.response_body(
        current_version=int(current["version"]) if current else None
    )
    out.pop("detail", None)
    return out


@app.post("/annotation-versions", status_code=201, tags=["annotations"],
          response_model=AnnotationVersionDetailOut)
def publish_annotation_version(body: dict = _ANNOTATION_BODY) -> dict | JSONResponse:
    """Submit the complete annotation set and publish it as a new version.

    Validation is atomic: a filename-set mismatch, an out-of-bounds box or a
    non-positive width/height produces ``422`` with the involved filenames
    in ``errors``/``missing``/``extra`` and **the current published version
    is retained**. A valid set is stored immutably and gets the next version
    number.
    """
    try:
        note = body.get("note") if isinstance(body, dict) and isinstance(body.get("note"), str) else None
        row, _report = _mgr().publish_annotations(body, note=note)
    except AnnotationValidationError as exc:
        return _annotation_error_response(exc)
    except AnnotationFormatError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _version_detail(row)


@app.get("/annotation-versions", tags=["annotations"])
def list_annotation_versions() -> dict:
    rows = _mgr().list_annotation_versions()
    current = _mgr().latest_annotation_version()
    return {
        "versions": [_version_meta(r) for r in rows],
        "current_version": int(current["version"]) if current else None,
    }


@app.get("/annotation-versions/{version}", tags=["annotations"],
         response_model=AnnotationVersionDetailOut)
def get_annotation_version(version: int) -> dict:
    row = _mgr().get_annotation_version(version)
    if row is None:
        raise HTTPException(404, f"unknown annotation version: {version}")
    return _version_detail(row)


@app.get("/annotations/current", tags=["annotations"],
         response_model=AnnotationVersionDetailOut)
def current_annotation_version() -> dict:
    row = _mgr().latest_annotation_version()
    if row is None:
        raise HTTPException(
            404,
            "no published annotation version yet; POST /annotation-versions first",
        )
    return _version_detail(row)


# Convenience aliases for annotator clients that prefer the resource path
# /annotations: POST submits+pushes a version (same validation/atomicity as
# /annotation-versions); GET lists published versions.
@app.post("/annotations", status_code=201, tags=["annotations"], include_in_schema=False)
def submit_annotations_alias(body: dict = _ANNOTATION_BODY) -> dict:
    return publish_annotation_version(body)


@app.get("/annotations", tags=["annotations"], include_in_schema=False)
def list_annotations_alias() -> dict:
    return list_annotation_versions()


# ----------------------------------------------------------------- sessions

@app.post("/sessions", status_code=201, tags=["sessions"])
def create_session(body: SessionCreate) -> dict:
    if not IMAGE_DIR.is_dir():
        raise HTTPException(500, f"image directory not found: {IMAGE_DIR}")
    try:
        meta, created = _mgr().get_or_create_session(
            body.seed,
            body.batch_size,
            mode=body.mode,
            annotation_version=body.annotation_version,
        )
    except NoPublishedAnnotationsError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "no_published_annotations",
                "message": str(exc),
            },
        ) from exc
    except UnknownAnnotationVersionError as exc:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "unknown_annotation_version",
                "annotation_version": exc.version,
                "message": str(exc),
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "session_id": meta.session_id,
        "seed": meta.seed,
        "batch_size": meta.batch_size,
        "mode": meta.mode,
        "annotation_version": meta.annotation_version,
        "next_batch": meta.next_batch,
        "total_batches": meta.total,
        "manifest": meta.manifest,
        "created": created,
    }


@app.get("/sessions", tags=["sessions"])
def list_sessions() -> dict:
    metas = _mgr().list_sessions()
    return {
        "sessions": [
            {
                "session_id": m.session_id,
                "seed": m.seed,
                "batch_size": m.batch_size,
                "mode": m.mode,
                "annotation_version": m.annotation_version,
                "next_batch": m.next_batch,
                "total_batches": m.total,
                "manifest": m.manifest,
            }
            for m in metas
        ]
    }


@app.get("/sessions/{session_id}", tags=["sessions"])
def session_detail(session_id: str) -> dict:
    meta = _mgr().get_meta(session_id)
    if meta is None:
        raise HTTPException(404, f"unknown session: {session_id}")
    return {
        "session_id": meta.session_id,
        "seed": meta.seed,
        "batch_size": meta.batch_size,
        "mode": meta.mode,
        "annotation_version": meta.annotation_version,
        "next_batch": meta.next_batch,
        "total_batches": meta.total,
        "manifest": meta.manifest,
    }


@app.get("/sessions/{session_id}/batches/next", response_model=BatchOut, tags=["sessions"])
def next_batch(session_id: str) -> BatchOut | JSONResponse:
    mgr = _mgr()
    if mgr.get_meta(session_id) is None:
        raise HTTPException(404, f"unknown session: {session_id}")
    try:
        result = mgr.get_next_batch(session_id)
    except StopIteration:
        raise HTTPException(409, "all batches confirmed")
    except BadImageError as exc:
        # Cursor is untouched; the same batch is retried on the next call.
        return JSONResponse(
            status_code=422,
            content={
                "detail": "one or more images could not be decoded; fix the "
                "files and retry this batch (no progress was consumed)",
                "bad_images": exc.filenames,
                "session_id": session_id,
            },
        )
    meta = mgr.get_meta(session_id)
    assert meta is not None

    items = [
        BatchItemOut(
            filename=item.filename,
            width=item.width,
            height=item.height,
            crop_left=item.left,
            crop_top=item.top,
            crop_size=224,
            sha256=item.sha256,
            content_type="image/png",
            png_base64=base64.b64encode(item.png_bytes).decode("ascii"),
            annotations=[
                DetectionBoxOut(
                    category=d.category,
                    x=d.x,
                    y=d.y,
                    width=d.width,
                    height=d.height,
                )
                for d in item.detections
            ],
        )
        for item in result.items
    ]
    return BatchOut(
        session_id=session_id,
        batch_idx=result.batch_idx,
        next_batch=meta.next_batch,
        total_batches=meta.total,
        mode=meta.mode,
        annotation_version=meta.annotation_version,
        annotations_sha256=result.detections_sha256,
        items=items,
        batch_sha256=result.sha256,
    )


@app.post("/sessions/{session_id}/confirm", response_model=ConfirmOut, tags=["sessions"])
def confirm_batch(session_id: str, body: ConfirmIn) -> ConfirmOut | JSONResponse:
    status, new_next = _mgr().confirm(session_id, body.batch_idx)
    meta = _mgr().get_meta(session_id)
    if status == "unknown":
        raise HTTPException(404, f"unknown session: {session_id}")
    assert meta is not None
    details = {
        "ok": "batch confirmed and cursor advanced",
        "duplicate": "batch was already confirmed; cursor unchanged (no skip)",
        "gap": (
            f"batch {body.batch_idx} is not the next unconfirmed batch; "
            "confirmations may not skip batches"
        ),
    }
    http_status = 200 if status == "ok" else 409
    return JSONResponse(
        status_code=http_status,
        content=ConfirmOut(
            session_id=session_id,
            batch_idx=body.batch_idx,
            status=status,
            next_batch=new_next,
            total_batches=meta.total,
            detail=details[status],
        ).model_dump(),
    )


@app.get("/sessions/{session_id}/debug", tags=["sessions"])
def debug_session(session_id: str) -> dict:
    info = _mgr().debug_slots(session_id)
    if info is None:
        raise HTTPException(404, f"unknown session: {session_id}")
    return {"session_id": session_id, "max_workers": 2, **info}
