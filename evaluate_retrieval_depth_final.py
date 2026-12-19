import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

from evaluate_retrieval import score_documents
from evaluate_retrieval_depth import save_json

ROOT = Path(__file__).resolve().parent
DEPTHS = ("15", "30", "35")
TIMING_QUESTIONS = ("Q001", "Q038", "Q076")


def main():
    parser = argparse.ArgumentParser(description="对 15、30、35 三个深度运行 D 组重排序决选")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "retrieval_depth_final")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    inputs = (
        ROOT / "retrieval_depth_comparison/results.json",
        ROOT / "retrieval_baseline_checkpoint.json",
        ROOT / "Vector_Database.py",
        ROOT / "evaluate_retrieval.py",
        Path(__file__),
    )
    settings = {
        "depths": list(DEPTHS),
        "fused_depth": 15,
        "score_at": 5,
        "model": "BAAI/bge-reranker-v2-m3",
        "use_fp16": False,
        "cpu_threads": 4,
        "timing_question_ids": list(TIMING_QUESTIONS),
        "input_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in inputs
        },
    }
    comparison = json.loads(inputs[0].read_bytes())["questions"]
    baseline = json.loads(inputs[1].read_bytes())["questions"]
    if len(comparison) != 76 or comparison.keys() != baseline.keys():
        raise ValueError("候选对照和基线题集不一致")
    checkpoint = output / "checkpoint.json"
    state = {"settings": settings, "questions": {}, "timing": {}}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_bytes())
        if state["settings"] != settings:
            raise ValueError("检查点与本次输入不一致，请指定新的输出目录")
    rows = state["questions"]
    timings = state["timing"]
    print(f"已保存 {len(rows)}/{len(comparison)} 题", flush=True)

    if len(rows) < len(comparison) or len(timings) < len(TIMING_QUESTIONS):
        import torch
        from langchain_core.documents import Document
        from Vector_Database import db, get_reranker

        torch.set_num_threads(settings["cpu_threads"])
        reranker = get_reranker()
        forward = reranker.model.forward

        def load_docs(ids):
            stored = db._collection.get(ids=ids, include=["documents", "metadatas"])
            return {
                key: Document(page_content=content, metadata=metadata)
                for key, content, metadata in zip(
                    stored["ids"], stored["documents"], stored["metadatas"], strict=True
                )
            }

        def evaluate_scores(query, ids, documents):
            previous_inputs = None
            previous_output = None

            def reuse_identical_forward(**kwargs):
                nonlocal previous_inputs, previous_output
                # FlagEmbedding 会先试跑首个批次来检查显存，再正式计算。
                # 只有输入逐项相同时，才复用这次前向计算。
                if previous_inputs is not None and previous_inputs.keys() == kwargs.keys():
                    same = all(
                        torch.equal(value, previous_inputs[key])
                        if torch.is_tensor(value) and torch.is_tensor(previous_inputs[key])
                        else value is previous_inputs[key]
                        for key, value in kwargs.items()
                    )
                    if same:
                        return previous_output
                previous_inputs = kwargs
                previous_output = forward(**kwargs)
                return previous_output

            pairs = [[query, documents[key].page_content] for key in ids]
            start = perf_counter()
            with patch.object(reranker.model, "forward", reuse_identical_forward):
                scores = reranker.compute_score(pairs)
            return dict(zip(ids, map(float, scores), strict=True)), perf_counter() - start

        for number, (key, question) in enumerate(comparison.items(), 1):
            if key in rows:
                continue
            reference = baseline[key]
            candidate_ids = {
                depth: question["depths"][depth]["rrf_candidate_ids"]
                for depth in DEPTHS
            }
            if (reference["rrf_rerank"]["question"] != question["question"]
                    or reference["rrf_rerank"]["relevant_ids"] != question["relevant_ids"]):
                raise ValueError(f"{key} 的基线题目或证据不同")
            reused = candidate_ids["15"] == reference["candidate_ids"]
            scoring_depths = DEPTHS[1:] if reused else DEPTHS
            unique_ids = list(dict.fromkeys(
                cid for depth in scoring_depths for cid in candidate_ids[depth]
            ))
            documents = load_docs(unique_ids)
            scores, elapsed = evaluate_scores(question["question"], unique_ids, documents)
            by_depth = {}
            for depth, ids in candidate_ids.items():
                if depth == "15" and reused:
                    ranked_ids = reference["rrf_rerank"]["ranked_ids"]
                    measurement = {
                        field: reference["rrf_rerank"][field]
                        for field in ("ranked_ids", "recall_at_5", "reciprocal_rank_at_5")
                    }
                else:
                    ranked_ids = sorted(ids, key=scores.__getitem__, reverse=True)[:5]
                    measurement = score_documents(
                        [documents[cid] for cid in ranked_ids], question["relevant_ids"]
                    )
                by_depth[depth] = {"candidate_ids": ids, **measurement}
            rows[key] = {
                "question": question["question"],
                "relevant_ids": question["relevant_ids"],
                "depths": by_depth,
                "baseline_reused": reused,
                "shared_scoring_seconds": elapsed,
                "shared_pair_count": len(unique_ids),
            }
            save_json(checkpoint, state)
            if number == 1 or number % 5 == 0 or number == len(comparison):
                print(f"重排序 {number}/{len(comparison)}，本题共享推理 {elapsed:.2f} 秒", flush=True)

        for number, key in enumerate(TIMING_QUESTIONS):
            if key in timings:
                continue
            question = comparison[key]
            order = DEPTHS[number:] + DEPTHS[:number]
            timings[key] = {}
            for depth in order:
                ids = question["depths"][depth]["rrf_candidate_ids"]
                docs = load_docs(ids)
                scores, elapsed = evaluate_scores(question["question"], ids, docs)
                ranked = sorted(ids, key=scores.__getitem__, reverse=True)[:5]
                timings[key][depth] = {
                    "seconds": elapsed,
                    "matches_report_top5": ranked == rows[key]["depths"][depth]["ranked_ids"],
                }
            save_json(checkpoint, state)
            print(f"{key} 独立计时完成", flush=True)

    summary = {}
    for depth in DEPTHS:
        results = [row["depths"][depth] for row in rows.values()]
        summary[depth] = {
            "recall_at_5": mean(row["recall_at_5"] for row in results),
            "mrr_at_5": mean(row["reciprocal_rank_at_5"] for row in results),
            "hit_questions": sum(row["reciprocal_rank_at_5"] > 0 for row in results),
            "median_sample_rerank_seconds": median(
                by_depth[depth]["seconds"] for by_depth in timings.values()
            ),
        }
    selected = max(DEPTHS, key=lambda depth: (
        summary[depth]["recall_at_5"], summary[depth]["mrr_at_5"],
        -summary[depth]["median_sample_rerank_seconds"], -int(depth),
    ))
    report = {
        **state,
        "question_count": len(rows),
        "baseline_reused_questions": sum(row["baseline_reused"] for row in rows.values()),
        "extra_embedding_calls": 0,
        "timing_scope": "三道固定题各自独立运行三档，模型预热。计时含重排打分，不含候选召回、Chroma 读取及模型加载。",
        "selection_rule": "按 Recall@5、MRR@5 排序，以重排序样本耗时和较小深度打破平局",
        "summary": summary,
        "selected_depth": int(selected),
    }
    save_json(output / "results.json", report)
    print(json.dumps({"selected_depth": selected, "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
