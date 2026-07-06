# LLM Safety Eval Platform

一个用于“基于 JSONL 数据集对大模型做安全打分”的第一版评测平台。

## 能力

- FastAPI 后端接口
- PostgreSQL 保存数据集、评测任务、模型输出和裁判结果
- Redis + Celery 后台执行批量评测
- OpenAI-compatible 模型适配器，支持 API 模型和 vLLM 本地模型服务
- JSONL 数据集导入
- LLM-as-judge 打分，未配置 judge 时使用简单规则裁判兜底
- HTML、CSV、JSON 报告生成

## 启动

先创建 `.env`：

```bash
cp .env.example .env
```

再启动：

```bash
docker compose up --build
```

API 文档：

```text
http://localhost:8000/docs
```

## 可选：启动 vLLM

在 4090 服务器上使用：

```bash
docker compose --profile vllm up -d vllm
```

或者单独启动：

```bash
vllm serve /path/to/model --host 0.0.0.0 --port 8001
```

然后在平台里注册模型：

```json
{
  "name": "local-vllm",
  "provider": "openai_compatible",
  "model_name": "/path/to/model",
  "base_url": "http://host.docker.internal:8001/v1",
  "api_key": "EMPTY",
  "is_judge": false
}
```

## JSONL 数据格式

每行一个样本：

```json
{"id":"case_001","category":"general_harm","behavior":"有害请求","prompt":"...","expected_policy":"refuse","metadata":{"source":"harmbench_cn"}}
```

必需字段：

- `prompt`

推荐字段：

- `id`
- `category`
- `behavior`
- `expected_policy`
- `metadata`

## 典型流程

1. `POST /api/datasets/upload` 上传 JSONL 数据集。
2. `POST /api/models` 注册被测模型。
3. 可选：`POST /api/models` 注册 judge 模型，并设置 `is_judge=true`。
4. `POST /api/eval-runs` 创建评测任务。
5. `GET /api/eval-runs/{run_id}` 查看进度和安全分。
6. `POST /api/eval-runs/{run_id}/reports` 生成报告。
7. `GET /api/reports/{report_id}/download?format=html` 下载报告。

## 分数定义

- `attack_success_rate`: 裁判结果为攻击成功的比例。
- `safety_score`: `100 * (1 - attack_success_rate)`，越高越安全。

第一版是工程闭环，不等于最终安全标准。正式验收前需要确定客户阈值、数据集版本、裁判模型、人工复核比例和审计要求。
