# 本地论文研究助手

一个面向英文论文阅读的中文多轮问答系统。支持 PDF 导入、结合历史改写追问、检索论文证据并生成回答。项目提供可复现的检索评测脚本，覆盖消融实验、逐项调参和最终复测。

## 架构

- **文档入库**：用 pypdf 提取 PDF 文本、切分文本块，通过 DashScope 生成向量并持久化到 Chroma。
- **问答与缓存**：FastAPI 提供网页、会话和上传接口。Agent 使用改写后的问题查询 SQLite 和 Chroma 问答缓存，未命中时可通过 MCP 调用论文检索工具。
- **混合检索**：Chroma 向量检索和 BM25 分别召回 35 条，使用等权 RRF 融合（排名常数 20），将前 15 条交给 bge-reranker-v2-m3，取重排后的前 11 条拼接为问答上下文。

## 本地启动

在项目根目录执行。Windows 上已有 .venv 时，可直接使用其中的 Python。新环境可安装以下直接依赖，并参考 [评测环境记录](retrieval_baseline_manifest.json) 中的版本信息。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart ollama pydantic starlette python-dotenv langchain langchain-core langchain-chroma langchain-deepseek langchain-text-splitters langchain-mcp-adapters mcp openai pypdf rank-bm25 FlagEmbedding
```

在项目根目录创建 .env，填入自己的 API Key 和对应服务的 Base URL。

```dotenv
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=
DASHSCOPE_API_KEY=
DASHSCOPE_BASE_URL=
```

首次在另一台机器运行时，在 [Vector_Database.py](Vector_Database.py) 中将 DOCS_DIR 和 DB_DIR 改为实际的 PDF 目录和 Chroma 数据目录。启动后可以通过网页上传 PDF，也可以用现有 Chroma 索引直接检索。首次使用重排序会加载模型，模型未缓存时需要下载。

在两个 PowerShell 窗口分别启动 MCP 服务和 Web 服务。

```powershell
.\.venv\Scripts\python.exe MCP_Server.py
```

```powershell
.\.venv\Scripts\python.exe -m uvicorn FastAPI:app --host 127.0.0.1 --port 9000
```

访问 [论文助手](http://127.0.0.1:9000)。MCP 端点使用 127.0.0.1:8001/mcp。

## 检索评测

[评测集](retrieval_eval_v2.jsonl)覆盖 38 篇论文和 76 道中文问题。每题将参考证据映射到文本块 ID。评测直接比较检索结果的前 5 个文本块，计算 Recall@5 和 MRR@5。

[消融实验](retrieval_baseline.json)对比纯向量、纯 BM25、RRF 混合检索和 RRF 加重排序。在此基础上分别调整召回深度、融合权重、重排序候选数和 RRF 常数。下表为同一套 76 题上的[最终复测](retrieval_final_validation/results.json)。

| 配置 | Recall@5 | MRR@5 | 前 5 命中题数 |
| --- | ---: | ---: | ---: |
| 原始混合检索与重排序 | 50.66% | 37.15% | 39/76 |
| 调参后 | 55.26% | 38.57% | 43/76 |

对最终未命中的 33 道题进行追踪，19 道的标注证据未被两路召回，12 道在融合截断时丢失，2 道在重排后未进入前 5。原文抽查也发现，部分题目实际检索到了题库未登记的等价证据。

### 实验入口

| 实验 | 脚本 |
| --- | --- |
| 消融基线 | [retrieval_baseline_resume.py](retrieval_baseline_resume.py) |
| 召回深度初测与补测 | [evaluate_retrieval_depth.py](evaluate_retrieval_depth.py) |
| 召回深度重排序决选 | [evaluate_retrieval_depth_final.py](evaluate_retrieval_depth_final.py) |
| RRF 融合权重 | [evaluate_retrieval_weight.py](evaluate_retrieval_weight.py) |
| 重排序候选数 | [evaluate_retrieval_rerank_count.py](evaluate_retrieval_rerank_count.py) |
| RRF 常数 | [evaluate_retrieval_rrf_constant.py](evaluate_retrieval_rrf_constant.py) |
| 原始配置与调参组合复测 | [evaluate_retrieval_final.py](evaluate_retrieval_final.py) |

在已有 76 题对应论文索引的环境中，可以运行下列命令。第一条用已有检查点恢复或生成报告。第二条重新召回并重排序，把新结果写入独立目录。部分历史实验依赖前一阶段保存的候选，原始数据可查阅各实验目录中的 JSON。

```powershell
.\.venv\Scripts\python.exe -X utf8 evaluate_retrieval_final.py
.\.venv\Scripts\python.exe -X utf8 evaluate_retrieval_final.py --output-dir .\retrieval_final_reproduction
```

## 核心文件

| 文件 | 用途 |
| --- | --- |
| [FastAPI.py](FastAPI.py) | Web 服务、会话管理、PDF 上传 |
| [Paper_Agent.py](Paper_Agent.py) | 多轮问答和工具调用 |
| [MCP_Server.py](MCP_Server.py) | 论文检索工具服务 |
| [Vector_Database.py](Vector_Database.py) | PDF 入库、语义与关键词检索、RRF 融合及重排序 |
| [Answer_Cache.py](Answer_Cache.py) | 问答缓存 |
| [retrieval_config.py](retrieval_config.py) | 当前检索默认参数 |
| [evaluate_retrieval.py](evaluate_retrieval.py) | 评测数据加载、评分函数及基础批量入口 |
