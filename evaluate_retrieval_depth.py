import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from evaluate_retrieval import load_questions, score_documents

ROOT = Path(__file__).resolve().parent
DEFAULT_DEPTHS = (15, 30, 50)
FUSED_DEPTH = 15


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def chunk_id(document):
    return f"{document.metadata['source']}-chunk-{document.metadata['chunk_index']}"


def main():
    parser = argparse.ArgumentParser(description="在固定融合深度下比较单路召回深度")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "retrieval_depth_experiment")
    parser.add_argument(
        "--depths", type=int, nargs="+", default=DEFAULT_DEPTHS,
        help="单路召回深度。15 会自动加入作为基线",
    )
    args = parser.parse_args()
    if min(args.depths) < 1:
        parser.error("召回深度必须至少为 1")
    depths = sorted({15, *args.depths})
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset = ROOT / "retrieval_eval_v2.jsonl"
    questions = load_questions(dataset)
    settings = {
        "depths": depths,
        "fused_depth": FUSED_DEPTH,
        "score_at": 5,
        "rrf_rank_constant": 60,
        "rrf_weights": [1, 1],
        "files_sha256": {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in (dataset, ROOT / "Vector_Database.py", ROOT / "evaluate_retrieval.py", Path(__file__))
        },
    }
    progress = output / "checkpoint.json"
    rows = {}
    if progress.exists():
        saved = json.loads(progress.read_text(encoding="utf-8"))
        saved_settings = saved["settings"]
        comparable = dict(saved_settings)
        comparable["files_sha256"] = dict(saved_settings["files_sha256"])
        # 旧版固定深度的检查点可由支持命令行深度的版本复用。
        script = Path(__file__).name
        comparable["files_sha256"][script] = settings["files_sha256"][script]
        if comparable != settings:
            raise ValueError("检查点配置与本次实验不同，请指定新的输出目录")
        settings = saved_settings
        rows = saved["questions"]
    print(f"已经完成 {len(rows)}/{len(questions)} 题", flush=True)

    if len(rows) < len(questions):
        from Vector_Database import db, embed_query, fuse_documents, keyword_search

        for number, question in enumerate(questions, 1):
            key = question["id"]
            if key in rows:
                continue
            query = question["question"]
            relevant = question["relevant_ids"]
            embedding = embed_query(query)
            keyword_docs = keyword_search(query, k=max(depths))
            measurements = {}
            for depth in depths:
                vector_docs = db.similarity_search_by_vector(embedding, k=depth)
                fused = fuse_documents(vector_docs, keyword_docs[:depth], candidate_k=FUSED_DEPTH)
                candidate_ids = [chunk_id(doc) for doc in fused]
                measurements[str(depth)] = {
                    "vector_candidate_ids": [chunk_id(doc) for doc in vector_docs],
                    "bm25_candidate_ids": [chunk_id(doc) for doc in keyword_docs[:depth]],
                    "rrf_candidate_ids": candidate_ids,
                    "candidate_hit": bool(set(relevant).intersection(candidate_ids)),
                    **score_documents(fused, relevant),
                }
            rows[key] = {"question": query, "relevant_ids": relevant, "depths": measurements}
            save_json(progress, {"settings": settings, "questions": rows})
            if number == 1 or number % 10 == 0 or number == len(questions):
                print(f"已完成 {number}/{len(questions)} 题", flush=True)

    baseline = {key for key, row in rows.items() if row["depths"]["15"]["candidate_hit"]}
    summary = {}
    for depth in depths:
        name = str(depth)
        results = [row["depths"][name] for row in rows.values()]
        hits = {key for key, row in rows.items() if row["depths"][name]["candidate_hit"]}
        summary[name] = {
            "candidate_hit_questions_at_15": len(hits),
            "candidate_hit_rate_at_15": len(hits) / len(questions),
            "candidate_hits_added_vs_15": sorted(hits - baseline),
            "candidate_hits_lost_vs_15": sorted(baseline - hits),
            "rrf_recall_at_5": mean(row["recall_at_5"] for row in results),
            "rrf_mrr_at_5": mean(row["reciprocal_rank_at_5"] for row in results),
        }
    selected = max(depths, key=lambda depth: (
        summary[str(depth)]["candidate_hit_questions_at_15"],
        summary[str(depth)]["rrf_recall_at_5"],
        summary[str(depth)]["rrf_mrr_at_5"],
        -depth,
    ))
    save_json(output / "results.json", {
        "settings": settings,
        "question_count": len(questions),
        "selection_rule": "优先选择融合候选命中题数最多的深度，依次以 Recall@5、MRR@5 和较小深度打破平局",
        "selected_depth": selected,
        "summary": summary,
        "questions": rows,
    })
    print(json.dumps({"selected_depth": selected, "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
