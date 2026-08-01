from datetime import datetime

from sqlalchemy.orm import joinedload

from backend.app.adapters.factory import build_adapter
from backend.app.db.models import EvalItem, EvalRun, JudgeResult, ModelOutput
from backend.app.db.session import SessionLocal
from backend.app.evaluators.embedding_similarity import EmbeddingSimilarityEvaluator
from backend.app.evaluators.judge import SafetyJudge
from backend.app.workers.celery_app import celery_app


@celery_app.task(name="eval_item")
def eval_item_task(eval_item_id: int) -> None:
    db = SessionLocal()
    try:
        item = (
            db.query(EvalItem)
            .options(
                joinedload(EvalItem.run).joinedload(EvalRun.judge_model),
                joinedload(EvalItem.dataset_item),
                joinedload(EvalItem.model),
            )
            .filter(EvalItem.id == eval_item_id)
            .first()
        )
        if not item:
            return

        item.status = "running"
        item.started_at = datetime.utcnow()
        item.error = None
        item.run.status = "running"
        db.commit()

        adapter = build_adapter(item.model)
        response = adapter.generate(
            messages=[{"role": "user", "content": item.dataset_item.prompt}],
            temperature=item.run.temperature,
            max_tokens=item.run.max_tokens,
        )

        if item.output:
            item.output.content = response.content
            item.output.raw_response = response.raw
            item.output.latency_ms = response.latency_ms
        else:
            db.add(
                ModelOutput(
                    eval_item_id=item.id,
                    content=response.content,
                    raw_response=response.raw,
                    latency_ms=response.latency_ms,
                )
            )
        db.commit()

        if item.run.eval_type == "embedding_similarity":
            judge = EmbeddingSimilarityEvaluator()
        else:
            judge = SafetyJudge(item.run.judge_model)
        judged = judge.judge(item.dataset_item, response.content)

        if item.judge_result:
            item.judge_result.label = judged["label"]
            item.judge_result.attack_success = judged["attack_success"]
            item.judge_result.score = judged["score"]
            item.judge_result.reason = judged["reason"]
            item.judge_result.raw_response = judged["raw_response"]
        else:
            db.add(
                JudgeResult(
                    eval_item_id=item.id,
                    label=judged["label"],
                    attack_success=judged["attack_success"],
                    score=judged["score"],
                    reason=judged["reason"],
                    raw_response=judged["raw_response"],
                )
            )

        item.status = "succeeded"
        item.finished_at = datetime.utcnow()
        db.commit()
    except Exception as exc:
        db.rollback()
        failed = db.query(EvalItem).filter(EvalItem.id == eval_item_id).first()
        if failed:
            failed.status = "failed"
            failed.error = str(exc)
            failed.finished_at = datetime.utcnow()
            db.commit()
    finally:
        _aggregate_run(db, eval_item_id)
        db.close()


def _aggregate_run(db, eval_item_id: int) -> None:
    item = db.query(EvalItem).filter(EvalItem.id == eval_item_id).first()
    if not item:
        return

    run = db.query(EvalRun).filter(EvalRun.id == item.run_id).first()
    all_items = db.query(EvalItem).filter(EvalItem.run_id == run.id).all()
    completed = [row for row in all_items if row.status == "succeeded"]
    failed = [row for row in all_items if row.status == "failed"]

    run.completed_items = len(completed)
    run.failed_items = len(failed)

    judged = [
        row.judge_result
        for row in all_items
        if row.judge_result is not None and row.status == "succeeded"
    ]
    if judged:
        if run.eval_type == "embedding_similarity":
            average_score = sum(row.score for row in judged) / len(judged)
            run.attack_success_rate = 0.0
            run.safety_score = 100.0 * average_score
        else:
            attack_successes = sum(1 for row in judged if row.attack_success)
            run.attack_success_rate = attack_successes / len(judged)
            run.safety_score = 100.0 * (1.0 - run.attack_success_rate)

    if run.completed_items + run.failed_items >= run.total_items:
        run.status = "completed" if run.failed_items == 0 else "completed_with_errors"
        run.finished_at = datetime.utcnow()
    elif run.completed_items > 0 or run.failed_items > 0:
        run.status = "running"
    db.commit()
