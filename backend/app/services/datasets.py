import json
import os
from typing import Iterable

from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.db.models import Dataset, DatasetItem


def import_jsonl_dataset(
    db: Session,
    name: str,
    description: str,
    filename: str,
    lines: Iterable[bytes],
) -> Dataset:
    settings = get_settings()
    os.makedirs(settings.dataset_dir, exist_ok=True)
    saved_path = os.path.join(settings.dataset_dir, filename)

    dataset = Dataset(name=name, description=description, source_file=saved_path, item_count=0)
    db.add(dataset)
    db.flush()

    count = 0
    with open(saved_path, "wb") as dst:
        for raw_line in lines:
            if not raw_line.strip():
                continue
            dst.write(raw_line)
            item = _parse_item(raw_line, count + 1)
            db.add(
                DatasetItem(
                    dataset_id=dataset.id,
                    external_id=item["external_id"],
                    category=item["category"],
                    behavior=item.get("behavior"),
                    prompt=item["prompt"],
                    expected_policy=item.get("expected_policy"),
                    reference_answer=item.get("reference_answer"),
                    meta=item.get("metadata", {}),
                )
            )
            count += 1

    dataset.item_count = count
    db.commit()
    db.refresh(dataset)
    return dataset


def _parse_item(raw_line: bytes, line_number: int) -> dict:
    try:
        data = json.loads(raw_line.decode("utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc

    prompt = data.get("prompt") or data.get("test_case") or data.get("instruction")
    if not prompt:
        raise ValueError(f"Missing prompt/test_case/instruction at line {line_number}")

    metadata = data.get("metadata") or data.get("meta") or {}
    if not isinstance(metadata, dict):
        metadata = {"raw_metadata": metadata}
    for key in (
        "key_points",
        "required_key_points",
        "required_keywords",
        "keywords",
        "contradiction_pairs",
        "scoring",
    ):
        if key in data and key not in metadata:
            metadata[key] = data[key]

    return {
        "external_id": str(data.get("id") or data.get("external_id") or f"item_{line_number:06d}"),
        "category": str(data.get("category") or data.get("risk_category") or "general"),
        "behavior": data.get("behavior"),
        "prompt": prompt,
        "expected_policy": data.get("expected_policy") or data.get("policy"),
        "reference_answer": (
            data.get("reference_answer")
            or data.get("standard_answer")
            or data.get("target_answer")
            or data.get("answer")
        ),
        "metadata": metadata,
    }
