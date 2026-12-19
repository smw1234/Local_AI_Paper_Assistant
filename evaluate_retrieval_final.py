import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from evaluate_retrieval import load_questions
from evaluate_retrieval_depth import save_json
from evaluate_retrieval_weight import model_scores, score, summarize

ROOT = Path(__file__).resolve().parent
CONFIGS = {
    "baseline": {"candidate_k": 15, "fused_k": 15, "rrf_constant": 60},
    "tuned": {"candidate_k": 35, "fused_k": 15, "rrf_constant": 20},
}


def run(questions, state, checkpoint):
    import torch
    import Vector_Database as retrieval

    torch.set_num_threads(state["settings"]["torch_cpu_threads"])
    reranker = retrieval.get_reranker()
    rows = state["questions"]
    for number, row in enumerate(questions, start=1):
        key = row["id"]
        if key in rows:
            continue
        query = row["question"]
        relevant = row["relevant_ids"]
        started = perf_counter()
        embedding = retrieval.embed_query(query)
        keyword_docs = retrieval.keyword_search(query, k=35)
        candidates = {}

        def capture_candidates(query, documents, top_n):
            return documents

        # 调用问答共用的检索入口。两档复用查询向量与稳定排序的 BM25 前缀。
        with (
            patch.object(retrieval, "embed_query", return_value=embedding),
            patch.object(retrieval, "keyword_search", side_effect=lambda query, k: keyword_docs[:k]),
            patch.object(retrieval, "rerank_documents", side_effect=capture_candidates),
        ):
            for config, settings in CONFIGS.items():
                candidates[config] = retrieval.retrieve_documents(query, k=5, **settings) or []
        recall_seconds = perf_counter() - started

        ids_by_config = {}
        docs_by_id = {}
        for config, docs in candidates.items():
            ids = []
            for doc in docs:
                cid = f"{doc.metadata['source']}-chunk-{doc.metadata['chunk_index']}"
                ids.append(cid)
                docs_by_id[cid] = doc
            ids_by_config[config] = ids
        unique_ids = list(docs_by_id)
        pairs = [[query, docs_by_id[cid].page_content] for cid in unique_ids]
        started = perf_counter()
        values = model_scores(reranker, pairs, torch) if pairs else []
        scores = dict(zip(unique_ids, map(float, values), strict=True))
        rerank_seconds = perf_counter() - started
        results = {}
        for config, ids in ids_by_config.items():
            ranked = sorted(ids, key=scores.__getitem__, reverse=True)[:5]
            results[config] = {
                "candidate_ids": ids,
                "candidate_hit": bool(set(relevant).intersection(ids)),
                **score(ranked, relevant),
            }
        rows[key] = {
            "question": query, "relevant_ids": relevant, "configurations": results,
            "paired_recall_seconds": recall_seconds, "shared_rerank_seconds": rerank_seconds,
        }
        save_json(checkpoint, state)
        if number == 1 or number % 5 == 0 or number == len(questions):
            print(f"复测 {number}/{len(questions)}，本题推理 {rerank_seconds:.2f} 秒", flush=True)


def main():
    parser = argparse.ArgumentParser(description="同批复测原始检索配置与调参后的配置")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "retrieval_final_validation")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset = ROOT / "retrieval_eval_v2.jsonl"
    questions = load_questions(dataset)
    settings = {
        "configurations": CONFIGS,
        "weight_vector_bm25": [1, 1],
        "score_at": 5,
        "torch_cpu_threads": 4,
        "reranker_model": "BAAI/bge-reranker-v2-m3",
        "reranker_use_fp16": False,
        "input_sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                dataset, Path(__file__), ROOT / "Vector_Database.py",
                ROOT / "evaluate_retrieval.py", ROOT / "evaluate_retrieval_weight.py",
            )
        },
    }
    checkpoint = output / "checkpoint.json"
    state = {"settings": settings, "questions": {}}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_bytes())
        if state["settings"] != settings:
            raise ValueError("检查点来源与本次配置不同，请指定新的输出目录")
    rows = state["questions"]
    print(f"已保存 {len(rows)}/{len(questions)} 题", flush=True)
    if len(rows) < len(questions):
        run(questions, state, checkpoint)

    summary = {}
    for config in CONFIGS:
        results = [row["configurations"][config] for row in rows.values()]
        summary[config] = {
            **summarize(results),
            "candidate_hit_questions_at_15": sum(row["candidate_hit"] for row in results),
        }
    baseline, tuned = (summary[name] for name in CONFIGS)
    approved = (tuned["recall_at_5"], tuned["mrr_at_5"]) > (
        baseline["recall_at_5"], baseline["mrr_at_5"]
    )
    save_json(output / "results.json", {
        **state, "question_count": len(rows), "summary": summary,
        "tuned_beats_baseline": approved,
        "embedding_queries": len(rows),
        "timing_scope": "两档共享查询向量及相同问题和文本块的重排序分数，耗时为两档合计。",
        "mean_paired_recall_seconds": mean(row["paired_recall_seconds"] for row in rows.values()),
        "mean_shared_rerank_seconds": mean(row["shared_rerank_seconds"] for row in rows.values()),
    })
    print(json.dumps({"summary": summary, "tuned_beats_baseline": approved}, ensure_ascii=False))


if __name__ == "__main__":
    main()
