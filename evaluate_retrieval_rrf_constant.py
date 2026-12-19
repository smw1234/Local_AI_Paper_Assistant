import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from evaluate_retrieval_depth import save_json
from evaluate_retrieval_weight import model_scores, score, summarize

ROOT = Path(__file__).resolve().parent
CONSTANTS = ("20", "60", "100")
BASELINE = "60"


def fuse(vector_ids, bm25_ids, constant):
    scores = {}
    for ranked_ids in (vector_ids, bm25_ids):
        for rank, cid in enumerate(ranked_ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1 / (constant + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)[:15]


def build_questions(recall, previous):
    if len(recall) != 76 or recall.keys() != previous.keys():
        raise ValueError("召回记录和重排序基线题集不一致")
    questions = {}
    for key, row in recall.items():
        source = row["depths"]["35"]
        baseline = previous[key]["counts"]["15"]
        relevant = row["relevant_ids"]
        if row["question"] != previous[key]["question"] or relevant != previous[key]["relevant_ids"]:
            raise ValueError(f"{key} 的问题或证据不一致")
        variants = {}
        for constant in CONSTANTS:
            ids = fuse(source["vector_candidate_ids"], source["bm25_candidate_ids"], int(constant))
            if constant == BASELINE and ids != baseline["candidate_ids"]:
                raise ValueError(f"{key} 的 RRF 60 候选与基线不一致")
            variants[constant] = {
                "candidate_ids": ids,
                "candidate_hit": bool(set(relevant).intersection(ids)),
                "rrf": score(ids, relevant),
            }
        questions[key] = {
            "question": row["question"], "relevant_ids": relevant, "constants": variants,
        }
    return questions


def rerank_questions(questions, previous, state, checkpoint):
    import torch
    from Vector_Database import db, get_reranker

    torch.set_num_threads(state["settings"]["torch_cpu_threads"])
    model = None
    rows = state["questions"]
    for number, (key, question) in enumerate(questions.items(), start=1):
        if key in rows:
            continue
        variants = question["constants"]
        reference = previous[key]["counts"]["15"]
        reused = {
            c: row["candidate_ids"] == reference["candidate_ids"]
            for c, row in variants.items()
        }
        pending = list(dict.fromkeys(
            cid for c, row in variants.items() if not reused[c] for cid in row["candidate_ids"]
        ))
        scores = {}
        elapsed = 0.0
        if pending:
            if model is None:
                model = get_reranker()
            stored = db._collection.get(ids=pending, include=["documents"])
            documents = dict(zip(stored["ids"], stored["documents"], strict=True))
            pairs = [[question["question"], documents[cid]] for cid in pending]
            start = perf_counter()
            scores = dict(zip(pending, model_scores(model, pairs, torch), strict=True))
            elapsed = perf_counter() - start

        for c, variant in variants.items():
            ranked = (
                reference["ranked_ids"] if reused[c]
                else sorted(variant["candidate_ids"], key=scores.__getitem__, reverse=True)
            )
            variant["rrf_rerank"] = score(ranked, question["relevant_ids"])
            variant["baseline_rerank_reused"] = reused[c]
        rows[key] = {**question, "new_scored_pairs": len(pending), "shared_rerank_seconds": elapsed}
        save_json(checkpoint, state)
        if number == 1 or number % 10 == 0 or number == len(questions):
            print(f"重排序 {number}/{len(questions)}，本题新增 {len(pending)} 对", flush=True)


def main():
    parser = argparse.ArgumentParser(description="对比 RRF 排名常数 20、60、100")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "retrieval_rrf_constant_experiment")
    parser.add_argument("--fusion-only", action="store_true", help="只运行 RRF 融合对照")
    args = parser.parse_args()
    path = args.output_dir.resolve()
    path.mkdir(parents=True, exist_ok=True)
    recall_path = ROOT / "retrieval_depth_comparison/results.json"
    baseline_path = ROOT / "retrieval_rerank_count_experiment/results.json"
    baseline = json.loads(baseline_path.read_bytes())
    if (
        baseline["selected_rerank_count"] != 15
        or baseline["settings"]["recall_depth"] != 35
        or baseline["settings"]["weights"] != [1, 1]
        or baseline["settings"]["rrf_constant"] != 60
    ):
        raise ValueError("上一轮结果的配置与本次固定参数不一致")
    settings = {
        "constants": list(map(int, CONSTANTS)),
        "recall_depth": 35,
        "weights": [1, 1],
        "rerank_count": 15,
        "score_at": 5,
        "model": "BAAI/bge-reranker-v2-m3",
        "use_fp16": False,
        "torch_cpu_threads": 4,
        "input_sha256": {
            file.relative_to(ROOT).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in (
                recall_path, baseline_path, Path(__file__), ROOT / "Vector_Database.py",
                ROOT / "evaluate_retrieval.py", ROOT / "evaluate_retrieval_weight.py",
            )
        },
    }
    previous = baseline["questions"]
    questions = build_questions(json.loads(recall_path.read_bytes())["questions"], previous)
    fusion = {}
    for constant in CONSTANTS:
        variants = [row["constants"][constant] for row in questions.values()]
        fusion[constant] = {
            "candidate_hit_questions_at_15": sum(v["candidate_hit"] for v in variants),
            **summarize([v["rrf"] for v in variants]),
        }
    save_json(path / "fusion_results.json", {
        "settings": settings, "question_count": len(questions), "summary": fusion, "questions": questions,
    })
    print(json.dumps(fusion, ensure_ascii=False), flush=True)
    if args.fusion_only:
        return

    checkpoint = path / "checkpoint.json"
    state = {"settings": settings, "questions": {}}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_bytes())
        if state["settings"] != settings:
            raise ValueError("检查点配置与本轮不同，请指定新的结果目录")
    rows = state["questions"]
    print(f"已保存 {len(rows)}/{len(questions)} 题重排序", flush=True)
    if len(rows) < len(questions):
        rerank_questions(questions, previous, state, checkpoint)
    reranked = {}
    for constant in CONSTANTS:
        variants = [row["constants"][constant] for row in rows.values()]
        reranked[constant] = {
            **summarize([v["rrf_rerank"] for v in variants]),
            "baseline_rerank_reused_questions": sum(v["baseline_rerank_reused"] for v in variants),
        }
    selected = max(CONSTANTS, key=lambda c: (
        reranked[c]["recall_at_5"], reranked[c]["mrr_at_5"], c == BASELINE, -int(c),
    ))
    save_json(path / "results.json", {
        **state,
        "question_count": len(rows),
        "fusion_summary": fusion,
        "rerank_summary": reranked,
        "selected_rrf_constant": int(selected),
        "selection_rule": "优先 Recall@5，再比较 MRR@5，完全并列时优先保留原值 60",
        "new_scored_pairs": sum(row["new_scored_pairs"] for row in rows.values()),
        "extra_embedding_calls": 0,
    })
    print(json.dumps({"selected_rrf_constant": selected, "rerank": reranked}, ensure_ascii=False))


if __name__ == "__main__":
    main()
