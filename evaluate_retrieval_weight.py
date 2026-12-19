import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from evaluate_retrieval import recall_at_k, reciprocal_rank_at_k
from evaluate_retrieval_depth import save_json

ROOT = Path(__file__).resolve().parent
WEIGHTS = (1, 2, 4)
DEPTH = "35"
FUSED_DEPTH = 15
RRF_CONSTANT = 60


def fuse(vector_ids, keyword_ids, vector_weight):
    scores = {}
    for weight, ids in ((vector_weight, vector_ids), (1, keyword_ids)):
        for rank, cid in enumerate(ids, 1):
            scores[cid] = scores.get(cid, 0.0) + weight / (RRF_CONSTANT + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)[:FUSED_DEPTH]


def score(ranked_ids, relevant):
    top = ranked_ids[:5]
    return {
        "ranked_ids": top,
        "recall_at_5": recall_at_k(relevant, top),
        "reciprocal_rank_at_5": reciprocal_rank_at_k(relevant, top),
    }


def summarize(results):
    return {
        "hit_questions": sum(item["reciprocal_rank_at_5"] > 0 for item in results),
        "recall_at_5": mean(item["recall_at_5"] for item in results),
        "mrr_at_5": mean(item["reciprocal_rank_at_5"] for item in results),
    }


def model_scores(reranker, pairs, torch):
    original_forward = reranker.model.forward
    previous_inputs = previous_output = None

    def reuse_identical_forward(**kwargs):
        nonlocal previous_inputs, previous_output
        if previous_inputs is not None and previous_inputs.keys() == kwargs.keys():
            if all(
                torch.equal(value, previous_inputs[key])
                if torch.is_tensor(value) and torch.is_tensor(previous_inputs[key])
                else value is previous_inputs[key]
                for key, value in kwargs.items()
            ):
                return previous_output
        previous_inputs = kwargs
        previous_output = original_forward(**kwargs)
        return previous_output

    with patch.object(reranker.model, "forward", reuse_identical_forward):
        return reranker.compute_score(pairs)


def main():
    parser = argparse.ArgumentParser(description="评测 RRF 向量:BM25 融合权重")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "retrieval_weight_experiment")
    parser.add_argument("--fusion-only", action="store_true", help="只计算融合结果")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    recall_path = ROOT / "retrieval_depth_comparison/results.json"
    baseline_path = ROOT / "retrieval_depth_final/results.json"
    settings = {
        "weights": [f"{weight}:1" for weight in WEIGHTS],
        "recall_depth": int(DEPTH),
        "fused_depth": FUSED_DEPTH,
        "rrf_constant": RRF_CONSTANT,
        "score_at": 5,
        "reranker_model": "BAAI/bge-reranker-v2-m3",
        "reranker_use_fp16": False,
        "torch_cpu_threads": 4,
        "input_sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                recall_path, baseline_path, Path(__file__),
                ROOT / "Vector_Database.py", ROOT / "evaluate_retrieval.py",
            )
        },
    }
    recall_rows = json.loads(recall_path.read_bytes())["questions"]
    reference = json.loads(baseline_path.read_bytes())["questions"]
    if len(recall_rows) != 76 or recall_rows.keys() != reference.keys():
        raise ValueError("两轮输入的题集不一致")

    questions = {}
    for key, row in recall_rows.items():
        source = row["depths"][DEPTH]
        known = reference[key]["depths"][DEPTH]
        relevant = row["relevant_ids"]
        if row["question"] != reference[key]["question"] or relevant != reference[key]["relevant_ids"]:
            raise ValueError(f"{key} 问题或标注和重排序基线不一致")
        variants = {}
        for weight in WEIGHTS:
            ids = fuse(source["vector_candidate_ids"], source["bm25_candidate_ids"], weight)
            if weight == 1 and (ids != source["rrf_candidate_ids"] or ids != known["candidate_ids"]):
                raise ValueError(f"{key} 的等权融合与基线不一致")
            variants[f"{weight}:1"] = {
                "candidate_ids": ids,
                "candidate_hit": bool(set(relevant).intersection(ids)),
                "rrf": score(ids, relevant),
            }
        questions[key] = {"question": row["question"], "relevant_ids": relevant, "weights": variants}

    fusion = {}
    for ratio in settings["weights"]:
        variants = [q["weights"][ratio] for q in questions.values()]
        fusion[ratio] = {
            "candidate_hit_questions_at_15": sum(v["candidate_hit"] for v in variants),
            **summarize([v["rrf"] for v in variants]),
        }
    save_json(output / "fusion_results.json", {
        "settings": settings, "question_count": len(questions),
        "summary": fusion, "questions": questions,
    })
    print(json.dumps({"fusion": fusion}, ensure_ascii=False), flush=True)
    if args.fusion_only:
        return

    checkpoint = output / "checkpoint.json"
    state = {"settings": settings, "questions": {}}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_bytes())
        if state["settings"] != settings:
            raise ValueError("检查点与本次设置不一致，请指定新的输出目录")
    rows = state["questions"]
    print(f"已保存 {len(rows)}/{len(questions)} 题重排序", flush=True)
    if len(rows) < len(questions):
        import torch
        from Vector_Database import db, get_reranker

        torch.set_num_threads(settings["torch_cpu_threads"])
        reranker = get_reranker()
        for number, (key, question) in enumerate(questions.items(), 1):
            if key in rows:
                continue
            variants = question["weights"]
            baseline_ids = variants["1:1"]["candidate_ids"]
            reused = {
                ratio: item["candidate_ids"] == baseline_ids for ratio, item in variants.items()
            }
            pending = list(dict.fromkeys(
                cid for ratio, item in variants.items() if not reused[ratio]
                for cid in item["candidate_ids"]
            ))
            elapsed = 0.0
            scores = {}
            if pending:
                stored = db._collection.get(ids=pending, include=["documents"])
                documents = dict(zip(stored["ids"], stored["documents"], strict=True))
                pairs = [[question["question"], documents[cid]] for cid in pending]
                start = perf_counter()
                scores = dict(zip(pending, model_scores(reranker, pairs, torch), strict=True))
                elapsed = perf_counter() - start
            for ratio, variant in variants.items():
                if reused[ratio]:
                    ranked = reference[key]["depths"][DEPTH]["ranked_ids"]
                else:
                    ranked = sorted(variant["candidate_ids"], key=scores.__getitem__, reverse=True)
                variant["rrf_rerank"] = score(ranked, question["relevant_ids"])
                variant["baseline_rerank_reused"] = reused[ratio]
            rows[key] = {
                **question, "shared_rerank_seconds": elapsed, "scored_pairs": len(pending),
            }
            save_json(checkpoint, state)
            if number == 1 or number % 5 == 0 or number == len(questions):
                print(f"重排序 {number}/{len(questions)}，本题新打分 {len(pending)} 对", flush=True)

    reranked = {}
    for ratio in settings["weights"]:
        variants = [q["weights"][ratio] for q in rows.values()]
        reranked[ratio] = {
            **summarize([v["rrf_rerank"] for v in variants]),
            "baseline_rerank_reused_questions": sum(v["baseline_rerank_reused"] for v in variants),
        }
    selected = max(settings["weights"], key=lambda ratio: (
        reranked[ratio]["recall_at_5"], reranked[ratio]["mrr_at_5"]
    ))
    report = {
        **state,
        "question_count": len(rows),
        "fusion_summary": fusion,
        "rerank_summary": reranked,
        "selected_weight": selected,
        "selection_rule": "先比较重排序后的 Recall@5，再比较 MRR@5，完全并列时保留更接近等权的配置",
        "shared_scored_pairs": sum(r["scored_pairs"] for r in rows.values()),
        "shared_rerank_seconds": sum(r["shared_rerank_seconds"] for r in rows.values()),
        "extra_embedding_calls": 0,
    }
    save_json(output / "results.json", report)
    print(json.dumps({"selected_weight": selected, "rerank": reranked}, ensure_ascii=False))


if __name__ == "__main__":
    main()
