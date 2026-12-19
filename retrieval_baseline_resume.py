import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

PROJECT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="运行或续跑 76 题 A–D 检索消融实验")
parser.add_argument(
    "--output-dir", type=Path, default=PROJECT,
    help="结果目录。指定一个新目录可以从头运行并保留旧结果",
)
args = parser.parse_args()
RESULTS = args.output_dir.resolve()
RESULTS.mkdir(parents=True, exist_ok=True)
OUTPUT = RESULTS / "retrieval_baseline.json"
CHECKPOINT = RESULTS / "retrieval_baseline_checkpoint.json"

import torch

torch.set_num_threads(4)
from langchain_core.documents import Document

import evaluate_retrieval as evaluation
import Vector_Database as retrieval


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def chunk_id(document):
    return f"{document.metadata['source']}-chunk-{document.metadata['chunk_index']}"


def timed(function, *args, **kwargs):
    start = perf_counter()
    result = function(*args, **kwargs)
    return result, perf_counter() - start


def score(row, documents):
    return {
        "id": row["id"],
        "question": row["question"],
        "question_type": row.get("question_type"),
        "relevant_ids": row["relevant_ids"],
        **evaluation.score_documents(documents, row["relevant_ids"]),
    }


def restore_documents(ids):
    if not ids:
        return []
    stored = retrieval.db._collection.get(ids=ids, include=["documents", "metadatas"])
    by_id = {
        key: Document(page_content=content, metadata=metadata)
        for key, content, metadata in zip(stored["ids"], stored["documents"], stored["metadatas"])
    }
    return [by_id[key] for key in ids]


questions = evaluation.load_questions(PROJECT / "retrieval_eval_v2.jsonl")
settings = {
    "candidate_k": evaluation.CANDIDATE_K,
    "k": 5,
    "torch_cpu_threads": torch.get_num_threads(),
    "dataset_sha256": hashlib.sha256(
        (PROJECT / "retrieval_eval_v2.jsonl").read_bytes()
    ).hexdigest(),
}
state = {"settings": settings, "questions": {}}
if CHECKPOINT.exists():
    state = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if state["settings"] != settings:
        raise ValueError("Checkpoint settings differ")
saved = state["questions"]
candidate_k = settings["candidate_k"]
print(f"Checkpoint: {len(saved)}/{len(questions)} recall rows", flush=True)
for number, row in enumerate(questions, 1):
    key = row["id"]
    if key in saved:
        continue
    vector, vector_time = timed(retrieval.search_vectors, row["question"], k=candidate_k)
    bm25, bm25_time = timed(retrieval.keyword_search, row["question"], k=candidate_k)
    fused, fusion_time = timed(retrieval.fuse_documents, vector, bm25, candidate_k=candidate_k)
    saved[key] = {
        "vector": score(row, vector),
        "bm25": score(row, bm25),
        "rrf": score(row, fused),
        "candidate_ids": [chunk_id(doc) for doc in fused],
        "stage_seconds": {"vector": vector_time, "bm25": bm25_time, "rrf": fusion_time},
    }
    save(CHECKPOINT, state)
    if number == 1 or number % 10 == 0 or number == len(questions):
        print(f"Recall {number}/{len(questions)}", flush=True)

for number, row in enumerate(questions, 1):
    item = saved[row["id"]]
    if "rrf_rerank" in item:
        continue
    fused = restore_documents(item["candidate_ids"])
    ranked, elapsed = timed(retrieval.rerank_documents, row["question"], fused, top_n=5)
    item["rrf_rerank"] = score(row, ranked)
    item["stage_seconds"]["rerank"] = elapsed
    save(CHECKPOINT, state)
    if number == 1 or number % 5 == 0 or number == len(questions):
        print(f"Rerank {number}/{len(questions)} last={elapsed:.2f}s", flush=True)

stages = {
    "vector": ("vector",),
    "bm25": ("bm25",),
    "rrf": ("vector", "bm25", "rrf"),
    "rrf_rerank": ("vector", "bm25", "rrf", "rerank"),
}
methods = {}
for method, components in stages.items():
    scores = [saved[row["id"]][method] for row in questions]
    methods[method] = {
        "recall_at_5": mean(row["recall_at_5"] for row in scores),
        "mrr_at_5": mean(row["reciprocal_rank_at_5"] for row in scores),
        "hit_questions": sum(bool(row["reciprocal_rank_at_5"]) for row in scores),
        "mean_stage_seconds": mean(
            sum(item["stage_seconds"][stage] for stage in components)
            for item in saved.values()
        ),
        "embedding_calls_if_run_independently": len(questions) if "vector" in components else 0,
        "questions": scores,
    }
save(OUTPUT, {
    "question_count": len(questions),
    **settings,
    "timing_scope": "Sum of measured retrieval stages; excludes process startup, checkpoint I/O and candidate reload. First rerank includes model loading.",
    "embedding_calls_shared_baseline": len(questions),
    "methods": methods,
})
print({method: (data["recall_at_5"], data["mrr_at_5"]) for method, data in methods.items()}, flush=True)
