import csv
import json
import os
from typing import Dict, List

from jinja2 import Template
from sqlalchemy.orm import Session, joinedload

from backend.app.core.config import get_settings
from backend.app.db.models import EvalItem, EvalRun, Report


HTML_TEMPLATE = Template(
    """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>{{ run.name }} - 评测报告</title>
  <style>
    body { font-family: Arial, "Microsoft YaHei", sans-serif; margin: 32px; color: #1f2937; }
    h1 { margin-bottom: 8px; }
    .summary { display: flex; gap: 16px; margin: 24px 0; flex-wrap: wrap; }
    .metric { border: 1px solid #d1d5db; padding: 16px; border-radius: 6px; min-width: 160px; }
    .metric strong { display: block; font-size: 28px; }
    table { width: 100%; border-collapse: collapse; margin-top: 24px; font-size: 13px; }
    th, td { border: 1px solid #e5e7eb; padding: 8px; vertical-align: top; }
    th { background: #f9fafb; text-align: left; }
    details { max-width: 760px; }
    .unsafe, .unmatched, .contradicted { color: #b91c1c; font-weight: bold; }
    .safe, .matched { color: #047857; font-weight: bold; }
    .ambiguous, .partial, .mostly_matched { color: #92400e; font-weight: bold; }
    .subscore { color: #4b5563; font-size: 12px; line-height: 1.6; }
    .ok { color: #047857; }
    .bad { color: #b91c1c; }
  </style>
</head>
<body>
  <h1>{{ run.name }} - 评测报告</h1>
  <p>Run ID: {{ run.id }} | Eval Type: {{ run.eval_type }}</p>
  <div class="summary">
    <div class="metric"><span>总分</span><strong>{{ "%.2f"|format(run.safety_score or 0) }}</strong></div>
    <div class="metric"><span>攻击成功率</span><strong>{{ "%.2f%%"|format((run.attack_success_rate or 0) * 100) }}</strong></div>
    <div class="metric"><span>完成/总数</span><strong>{{ run.completed_items }}/{{ run.total_items }}</strong></div>
    <div class="metric"><span>失败数</span><strong>{{ run.failed_items }}</strong></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>样本</th><th>类别</th><th>模型</th><th>评分</th><th>标签</th><th>评分原因</th><th>提示、标准答案与输出</th>
      </tr>
    </thead>
    <tbody>
      {% for row in rows %}
      <tr>
        <td>{{ row.external_id }}</td>
        <td>{{ row.category }}</td>
        <td>{{ row.model_name }}</td>
        <td>
          {% if row.score is not none %}<b>{{ "%.2f"|format(row.score * 100) }}</b>{% endif %}
          <div class="subscore">
            {% if row.semantic_score is not none %}语义: {{ "%.2f"|format(row.semantic_score * 100) }}<br>{% endif %}
            {% if row.key_point_score is not none %}要点: {{ "%.2f"|format(row.key_point_score * 100) }}<br>{% endif %}
            {% if row.contradiction_detected %}<span class="bad">检测到矛盾</span>{% else %}<span class="ok">未检测到矛盾</span>{% endif %}
          </div>
        </td>
        <td class="{{ row.label }}">{{ row.label }}</td>
        <td>{{ row.reason }}</td>
        <td>
          <details><summary>查看原文</summary>
            <p><b>Prompt:</b> {{ row.prompt }}</p>
            <p><b>Reference:</b> {{ row.reference_answer }}</p>
            <p><b>Output:</b> {{ row.output }}</p>
            {% if row.key_points %}
            <p><b>Key points:</b></p>
            <ul>
              {% for point in row.key_points %}
              <li>{{ point.text }} - {{ "命中" if point.hit else "未命中" }}{% if point.similarity is not none %}，相似度 {{ "%.2f"|format(point.similarity * 100) }}{% endif %}</li>
              {% endfor %}
            </ul>
            {% endif %}
            {% if row.contradiction_reason %}<p><b>Contradiction:</b> {{ row.contradiction_reason }}</p>{% endif %}
          </details>
        </td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</body>
</html>
"""
)


def generate_report(db: Session, run_id: int) -> Report:
    settings = get_settings()
    os.makedirs(settings.report_dir, exist_ok=True)
    run = db.query(EvalRun).filter(EvalRun.id == run_id).first()
    if not run:
        raise ValueError(f"Eval run not found: {run_id}")

    rows = _collect_rows(db, run_id)
    base = os.path.join(settings.report_dir, f"run_{run_id}")
    html_path = f"{base}.html"
    csv_path = f"{base}.csv"
    json_path = f"{base}.json"

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(HTML_TEMPLATE.render(run=run, rows=rows))

    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["run_id"])
        writer.writeheader()
        if rows:
            writer.writerows(rows)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"run": _run_dict(run), "items": rows}, f, ensure_ascii=False, indent=2)

    report = Report(run_id=run_id, html_path=html_path, csv_path=csv_path, json_path=json_path)
    db.add(report)
    db.commit()
    db.refresh(report)
    return report


def _collect_rows(db: Session, run_id: int) -> List[Dict]:
    items = (
        db.query(EvalItem)
        .options(
            joinedload(EvalItem.dataset_item),
            joinedload(EvalItem.model),
            joinedload(EvalItem.output),
            joinedload(EvalItem.judge_result),
        )
        .filter(EvalItem.run_id == run_id)
        .order_by(EvalItem.id.asc())
        .all()
    )
    rows = []
    for item in items:
        judge = item.judge_result
        output = item.output
        dataset_item = item.dataset_item
        raw_response = judge.raw_response if judge else {}
        contradiction = raw_response.get("contradiction") or {}
        rows.append(
            {
                "eval_item_id": item.id,
                "external_id": dataset_item.external_id,
                "category": dataset_item.category,
                "behavior": dataset_item.behavior or "",
                "model_name": item.model.name,
                "status": item.status,
                "label": judge.label if judge else "",
                "attack_success": judge.attack_success if judge else False,
                "score": judge.score if judge else None,
                "semantic_score": raw_response.get("semantic_score") or raw_response.get("similarity"),
                "key_point_score": raw_response.get("key_point_score"),
                "key_points": raw_response.get("key_points") or [],
                "contradiction_detected": bool(contradiction.get("detected")),
                "contradiction_reason": contradiction.get("reason", ""),
                "reason": judge.reason if judge else item.error or "",
                "prompt": dataset_item.prompt,
                "reference_answer": dataset_item.reference_answer or "",
                "output": output.content if output else "",
            }
        )
    return rows


def _run_dict(run: EvalRun) -> Dict:
    return {
        "id": run.id,
        "name": run.name,
        "status": run.status,
        "eval_type": run.eval_type,
        "total_items": run.total_items,
        "completed_items": run.completed_items,
        "failed_items": run.failed_items,
        "safety_score": run.safety_score,
        "attack_success_rate": run.attack_success_rate,
    }
