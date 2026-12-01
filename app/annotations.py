"""Annotation submission parsing and validation.

Annotators submit the **whole** annotation set keyed by sample filename::

    {
      "annotations": {
        "sample_00.png": [
          {"category": "cat", "x": 10, "y": 20, "width": 30, "height": 40}
        ],
        "sample_01.png": []          # negative sample -> empty list
      }
    }

Rules enforced here (a failure rejects the submission and never touches the
currently published version):

* the filename set must equal the image files in ``IMAGE_DIR`` exactly
  (missing annotations and unknown filenames are both reported);
* every box has a non-empty ``category``;
* ``x``/``y``/``width``/``height`` are integer pixel coordinates;
* ``width > 0`` and ``height > 0``;
* the whole box lies inside the original image (``x + width <= width`` etc.).

The parser also accepts a few common tolerant shapes (bare filename mapping,
``label``/``class`` category aliases, ``bbox`` arrays and ``x1/y1/x2/y2``
corners); the canonical stored form is always the one above.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from .batching import AnnotationBox, list_image_files


class AnnotationFormatError(ValueError):
    """The submission is not a JSON object of filename -> box lists."""


@dataclass
class ValidationReport:
    valid: bool
    # One entry per involved filename: {"filename": str, "issues": [str, ...]}
    errors: list[dict[str, Any]] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    file_count: int = 0
    box_count: int = 0

    def response_body(self, current_version: int | None = None) -> dict[str, Any]:
        return {
            "detail": (
                "annotation validation failed; the current published version "
                "was retained"
            ),
            "valid": False,
            "errors": self.errors,
            "missing": self.missing,
            "extra": self.extra,
            "file_count": self.file_count,
            "box_count": self.box_count,
            "current_version": current_version,
        }


class AnnotationValidationError(Exception):
    """Raised when a submitted annotation set fails validation."""

    def __init__(self, report: ValidationReport):
        self.report = report
        names = ", ".join(e["filename"] for e in report.errors)
        super().__init__(f"invalid annotations for: {names}")


# ---------------------------------------------------------------- parsing

def _as_int(value: Any) -> int | None:
    """Coerce integral numbers (incl. 10.0) to int; reject the rest."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _parse_category(raw: Any) -> tuple[str | int | None, list[str]]:
    """Accept a non-empty label string or an integer class id."""
    if isinstance(raw, bool):
        return None, ["'category' must be a non-empty string or integer class id"]
    if isinstance(raw, int):
        return raw, []
    if isinstance(raw, str):
        label = raw.strip()
        if not label:
            return None, ["'category' must be a non-empty string"]
        return label, []
    return None, ["'category' must be a non-empty string or integer class id"]


def _parse_box(raw: Any, index: int) -> tuple[AnnotationBox | None, list[str]]:
    issues: list[str] = []
    if not isinstance(raw, dict):
        return None, [f"box {index}: must be an object with category and bounds"]

    category_raw = raw.get(
        "category",
        raw.get("category_id",
                raw.get("label",
                        raw.get("class",
                                raw.get("class_name", raw.get("class_id"))))),
    )
    category, cat_issues = _parse_category(category_raw)
    issues.extend(f"box {index}: {msg}" for msg in cat_issues)

    # Tolerate a [x, y, width, height] bbox array.
    bbox = raw.get("bbox", raw.get("box"))
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        bx, by, bw, bh = bbox
        raw = {**raw, "x": raw.get("x", bx), "y": raw.get("y", by),
               "width": raw.get("width", bw), "height": raw.get("height", bh)}

    x = _as_int(raw.get("x"))
    if x is None and raw.get("x1") is not None:
        x = _as_int(raw.get("x1"))
    y = _as_int(raw.get("y"))
    if y is None and raw.get("y1") is not None:
        y = _as_int(raw.get("y1"))
    width = _as_int(raw.get("width"))
    height = _as_int(raw.get("height"))

    # Tolerate absolute-corner form x1/y1/x2/y2 (x/y or x1/y1 is the origin).
    if width is None and raw.get("x2") is not None and x is not None:
        x2 = _as_int(raw.get("x2"))
        if x2 is not None:
            width = x2 - x
    if height is None and raw.get("y2") is not None and y is not None:
        y2 = _as_int(raw.get("y2"))
        if y2 is not None:
            height = y2 - y

    for name, val in (("x", x), ("y", y), ("width", width), ("height", height)):
        if val is None:
            issues.append(f"box {index}: '{name}' must be an integer pixel coordinate")
    if width is not None and width <= 0:
        issues.append(f"box {index}: width must be > 0 (got {width})")
    if height is not None and height <= 0:
        issues.append(f"box {index}: height must be > 0 (got {height})")
    if x is not None and x < 0:
        issues.append(f"box {index}: x must be >= 0 (got {x})")
    if y is not None and y < 0:
        issues.append(f"box {index}: y must be >= 0 (got {y})")

    if issues:
        return None, issues
    assert x is not None and y is not None and width is not None and height is not None
    assert category is not None
    return AnnotationBox(category=category, x=x, y=y, width=width, height=height), []


def parse_submission(body: Any) -> dict[str, list[AnnotationBox]]:
    """Normalize any accepted submission shape to filename -> boxes.

    Raises :class:`AnnotationFormatError` for a structurally unusable body.
    """
    if not isinstance(body, dict):
        raise AnnotationFormatError(
            "body must be a JSON object: {\"annotations\": {filename: [boxes]}}"
        )
    if isinstance(body.get("annotations"), dict):
        raw_doc = body["annotations"]
    else:
        # Bare mapping: {"sample_00.png": [ ... ], ...}.
        raw_doc = body

    doc: dict[str, list[AnnotationBox]] = {}
    for filename, raw_boxes in raw_doc.items():
        if not isinstance(filename, str) or not filename:
            raise AnnotationFormatError("annotation keys must be non-empty filenames")
        if not isinstance(raw_boxes, list):
            raise AnnotationFormatError(
                f"annotations for {filename!r} must be a list of boxes "
                "(use [] for a negative sample)"
            )
        boxes: list[AnnotationBox] = []
        for i, raw_box in enumerate(raw_boxes):
            box, issues = _parse_box(raw_box, i)
            if box is None:
                # Structural coordinate problems are surfaced by validation,
                # but parsing must not silently drop them: keep a marker via
                # raising is too coarse for the per-filename report, so store
                # nothing and let validate re-run parse with issue capture.
                raise AnnotationFormatError(f"{filename}: {'; '.join(issues)}")
            boxes.append(box)
        doc[filename] = boxes
    return doc


def parse_submission_lenient(body: Any) -> tuple[dict[str, list[AnnotationBox]], list[dict[str, Any]]]:
    """Like :func:`parse_submission` but collects per-file parse issues.

    Returns the parseable document plus error entries for boxes that could
    not be parsed (so the publish endpoint can report filenames instead of
    returning a generic 422).
    """
    if not isinstance(body, dict):
        raise AnnotationFormatError(
            "body must be a JSON object: {\"annotations\": {filename: [boxes]}}"
        )
    raw_doc = body["annotations"] if isinstance(body.get("annotations"), dict) else body

    doc: dict[str, list[AnnotationBox]] = {}
    errors: list[dict[str, Any]] = []
    for filename, raw_boxes in raw_doc.items():
        if not isinstance(filename, str) or not filename:
            raise AnnotationFormatError("annotation keys must be non-empty filenames")
        if not isinstance(raw_boxes, list):
            errors.append({
                "filename": filename,
                "issues": ["annotation value must be a list of boxes ([] for negative)"],
            })
            continue
        boxes: list[AnnotationBox] = []
        file_issues: list[str] = []
        for i, raw_box in enumerate(raw_boxes):
            box, issues = _parse_box(raw_box, i)
            if box is None:
                file_issues.extend(issues)
            else:
                boxes.append(box)
        if file_issues:
            errors.append({"filename": filename, "issues": file_issues})
        doc[filename] = boxes
    return doc, errors


# ------------------------------------------------------------- validation

def _image_dimensions(image_dir: Path) -> dict[str, tuple[int, int]]:
    dims: dict[str, tuple[int, int]] = {}
    for path in list_image_files(image_dir):
        try:
            with Image.open(path) as im:
                im.load()
                dims[path.name] = (im.width, im.height)
        except (UnidentifiedImageError, OSError, ValueError):
            dims[path.name] = (-1, -1)
    return dims


def validate_document(
    doc: dict[str, list[AnnotationBox]], image_dir: Path
) -> ValidationReport:
    """Validate a parsed annotation set against the sample image directory."""
    image_files = list_image_files(image_dir)
    image_names = {p.name for p in image_files}
    dims = _image_dimensions(image_dir)

    submitted = set(doc)
    missing = sorted(image_names - submitted)
    extra = sorted(submitted - image_names)

    errors: list[dict[str, Any]] = []
    for name in missing:
        errors.append({
            "filename": name,
            "issues": [
                "missing annotation list for this sample; submit every sample "
                "filename (negative samples use an empty list)"
            ],
        })
    for name in extra:
        errors.append({
            "filename": name,
            "issues": ["no sample image with this filename in the image directory"],
        })

    box_count = 0
    for filename in sorted(submitted & image_names):
        boxes = doc[filename]
        box_count += len(boxes)
        issues: list[str] = []
        width, height = dims.get(filename, (-1, -1))
        if width < 0 or height < 0:
            issues.append("sample image could not be decoded; cannot verify bounds")
        for i, box in enumerate(boxes):
            if isinstance(box.category, str):
                if not box.category.strip():
                    issues.append(f"box {i}: 'category' must be a non-empty string")
            elif not isinstance(box.category, int) or isinstance(box.category, bool):
                issues.append(
                    f"box {i}: 'category' must be a non-empty string or integer class id"
                )
            if box.width <= 0:
                issues.append(f"box {i}: width must be > 0 (got {box.width})")
            if box.height <= 0:
                issues.append(f"box {i}: height must be > 0 (got {box.height})")
            if box.x < 0:
                issues.append(f"box {i}: x must be >= 0 (got {box.x})")
            if box.y < 0:
                issues.append(f"box {i}: y must be >= 0 (got {box.y})")
            if width > 0 and height > 0:
                if box.x + box.width > width:
                    issues.append(
                        f"box {i} ({box.category!r}): x+width={box.x + box.width} "
                        f"exceeds image width {width}"
                    )
                if box.y + box.height > height:
                    issues.append(
                        f"box {i} ({box.category!r}): y+height={box.y + box.height} "
                        f"exceeds image height {height}"
                    )
        if issues:
            errors.append({"filename": filename, "issues": issues})

    valid = not errors
    return ValidationReport(
        valid=valid,
        errors=errors,
        missing=missing,
        extra=extra,
        file_count=len(doc),
        box_count=box_count,
    )


def canonical_document(doc: dict[str, list[AnnotationBox]]) -> dict[str, list[dict[str, int | str]]]:
    """Return the canonical JSON-serializable form with sorted filenames."""
    return {
        name: [
            {"category": b.category, "x": b.x, "y": b.y,
             "width": b.width, "height": b.height}
            for b in doc[name]
        ]
        for name in sorted(doc)
    }


def document_json(doc: dict[str, list[AnnotationBox]]) -> str:
    return json.dumps(canonical_document(doc), ensure_ascii=False, sort_keys=True)


def document_fingerprint(doc: dict[str, list[AnnotationBox]]) -> str:
    return hashlib.sha256(document_json(doc).encode("utf-8")).hexdigest()


def load_document(raw_json: str) -> dict[str, tuple[AnnotationBox, ...]]:
    """Load a stored canonical annotation document into build-time maps."""
    data = json.loads(raw_json)
    out: dict[str, tuple[AnnotationBox, ...]] = {}
    for filename, boxes in data.items():
        out[filename] = tuple(
            AnnotationBox(
                category=b["category"], x=int(b["x"]), y=int(b["y"]),
                width=int(b["width"]), height=int(b["height"]),
            )
            for b in boxes
        )
    return out
