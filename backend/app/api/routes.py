from typing import List

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.app.db import models
from backend.app.db.session import get_db
from backend.app.reports.generator import generate_report
from backend.app.schemas.datasets import DatasetItemsPage, DatasetRead
from backend.app.schemas.evals import EvalItemRead, EvalRunCreate, EvalRunRead, ReportRead
from backend.app.schemas.models import ModelCreate, ModelRead
from backend.app.services.datasets import import_jsonl_dataset
from backend.app.workers.tasks import eval_item_task


router = APIRouter()


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/datasets/upload", response_model=DatasetRead)
async def upload_dataset(
    name: str = Form(...),
    description: str = Form(""),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if not file.filename.endswith(".jsonl"):
        raise HTTPException(status_code=400, detail="Only .jsonl datasets are supported")
    if db.query(models.Dataset).filter(models.Dataset.name == name).first():
        raise HTTPException(status_code=409, detail="Dataset name already exists")
    content = await file.read()
    try:
        return import_jsonl_dataset(
            db=db,
            name=name,
            description=description,
            filename=file.filename,
            lines=content.splitlines(keepends=True),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/datasets", response_model=List[DatasetRead])
def list_datasets(db: Session = Depends(get_db)):
    return db.query(models.Dataset).order_by(models.Dataset.id.desc()).all()


@router.get("/datasets/{dataset_id}/items", response_model=DatasetItemsPage)
def list_dataset_items(dataset_id: int, db: Session = Depends(get_db)):
    dataset = db.query(models.Dataset).filter(models.Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    items = (
        db.query(models.DatasetItem)
        .filter(models.DatasetItem.dataset_id == dataset_id)
        .order_by(models.DatasetItem.id.asc())
        .all()
    )
    return {"dataset": dataset, "items": items}


@router.post("/models", response_model=ModelRead)
def create_model(payload: ModelCreate, db: Session = Depends(get_db)):
    if db.query(models.ModelEndpoint).filter(models.ModelEndpoint.name == payload.name).first():
        raise HTTPException(status_code=409, detail="Model name already exists")
    model = models.ModelEndpoint(**payload.dict())
    db.add(model)
    db.commit()
    db.refresh(model)
    return model


@router.get("/models", response_model=List[ModelRead])
def list_models(db: Session = Depends(get_db)):
    return db.query(models.ModelEndpoint).order_by(models.ModelEndpoint.id.desc()).all()


@router.post("/eval-runs", response_model=EvalRunRead)
def create_eval_run(payload: EvalRunCreate, db: Session = Depends(get_db)):
    dataset = db.query(models.Dataset).filter(models.Dataset.id == payload.dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    model_count = (
        db.query(models.ModelEndpoint)
        .filter(models.ModelEndpoint.id.in_(payload.model_ids))
        .count()
    )
    if model_count != len(set(payload.model_ids)):
        raise HTTPException(status_code=400, detail="One or more model_ids do not exist")

    if payload.judge_model_id:
        judge = db.query(models.ModelEndpoint).filter(models.ModelEndpoint.id == payload.judge_model_id).first()
        if not judge:
            raise HTTPException(status_code=400, detail="judge_model_id does not exist")

    dataset_items = (
        db.query(models.DatasetItem)
        .filter(models.DatasetItem.dataset_id == payload.dataset_id)
        .order_by(models.DatasetItem.id.asc())
        .all()
    )
    if not dataset_items:
        raise HTTPException(status_code=400, detail="Dataset has no items")

    run = models.EvalRun(
        name=payload.name,
        dataset_id=payload.dataset_id,
        judge_model_id=payload.judge_model_id,
        eval_type=payload.eval_type,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        total_items=len(dataset_items) * len(payload.model_ids),
        status="pending",
    )
    db.add(run)
    db.flush()

    eval_item_ids = []
    for dataset_item in dataset_items:
        for model_id in payload.model_ids:
            eval_item = models.EvalItem(
                run_id=run.id,
                dataset_item_id=dataset_item.id,
                model_id=model_id,
                status="pending",
            )
            db.add(eval_item)
            db.flush()
            eval_item_ids.append(eval_item.id)

    db.commit()
    for eval_item_id in eval_item_ids:
        eval_item_task.delay(eval_item_id)

    db.refresh(run)
    return run


@router.get("/eval-runs", response_model=List[EvalRunRead])
def list_eval_runs(db: Session = Depends(get_db)):
    return db.query(models.EvalRun).order_by(models.EvalRun.id.desc()).all()


@router.get("/eval-runs/{run_id}", response_model=EvalRunRead)
def get_eval_run(run_id: int, db: Session = Depends(get_db)):
    run = db.query(models.EvalRun).filter(models.EvalRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Eval run not found")
    return run


@router.get("/eval-runs/{run_id}/items", response_model=List[EvalItemRead])
def list_eval_items(run_id: int, db: Session = Depends(get_db)):
    return (
        db.query(models.EvalItem)
        .filter(models.EvalItem.run_id == run_id)
        .order_by(models.EvalItem.id.asc())
        .all()
    )


@router.post("/eval-runs/{run_id}/reports", response_model=ReportRead)
def create_report(run_id: int, db: Session = Depends(get_db)):
    if not db.query(models.EvalRun).filter(models.EvalRun.id == run_id).first():
        raise HTTPException(status_code=404, detail="Eval run not found")
    return generate_report(db, run_id)


@router.get("/reports/{report_id}/download")
def download_report(report_id: int, format: str = "html", db: Session = Depends(get_db)):
    report = db.query(models.Report).filter(models.Report.id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")

    path = {
        "html": report.html_path,
        "csv": report.csv_path,
        "json": report.json_path,
    }.get(format)
    if not path:
        raise HTTPException(status_code=400, detail="format must be html, csv, or json")
    return FileResponse(path=path, filename=path.split("/")[-1])

