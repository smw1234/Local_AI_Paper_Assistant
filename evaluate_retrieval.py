import argparse
import json
from pathlib import Path
from statistics import mean


def recall_at_k(
    relevant_ids: list[str],
    ranked_ids: list[str],
    k: int = 5,
) -> float:
    """计算单题的 Recall@K，也就是前 K 条找回了多少比例的正确证据。"""
    if k < 1:
        raise ValueError("k 必须至少为 1")

    # 标准证据和召回结果都用集合去重，避免重复 ID 被多算。
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("本题缺少正确证据的 chunk_id")

    retrieved = set(ranked_ids[:k])
    hits = relevant & retrieved
    return len(hits) / len(relevant)


def reciprocal_rank_at_k(
    relevant_ids: list[str],
    ranked_ids: list[str],
    k: int = 5,
) -> float:
    """计算单题的倒数排名。前 K 条都没命中时返回 0。"""
    if k < 1:
        raise ValueError("k 必须至少为 1")

    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("本题缺少正确证据的 chunk_id")

    # 排名从 1 开始。找到第一条正确证据就返回 1 / 排名。
    for rank, chunk_id in enumerate(ranked_ids[:k], start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0

def evaluate_one(question: str, relevant_ids: list[str]) -> dict:
    """用当前检索方案评测一道已经标注正确文本块的问题。"""
    if not relevant_ids:
        raise ValueError("请先给这道题标注正确证据的 chunk_id")

    # 实际检索时才加载项目配置，单独使用评分函数时无需初始化检索。
    from Vector_Database import retrieve_documents

    return score_documents(retrieve_documents(question) or [], relevant_ids)


def score_documents(docs, relevant_ids):
    # 沿用入库时的 ID 格式，并保留重排序后的顺序。
    ranked_ids = [
        f"{doc.metadata['source']}-chunk-{doc.metadata['chunk_index']}"
        for doc in docs
    ]

    return {
        "ranked_ids": ranked_ids[:5],
        "recall_at_5": recall_at_k(relevant_ids, ranked_ids, k=5),
        "reciprocal_rank_at_5": reciprocal_rank_at_k(
            relevant_ids, ranked_ids, k=5
        ),
    }

METHODS = ("vector", "bm25", "rrf", "rrf_rerank")
CANDIDATE_K = 15


def load_questions(path):
    questions = []
    seen = set()
    with path.open(encoding="utf-8-sig") as dataset:
        for line_number, line in enumerate(dataset, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} 应为 JSON 对象")
            question_id = row.get("id")
            question = row.get("question")
            relevant_ids = row.get("relevant_ids")
            if (
                not isinstance(question_id, str) or not question_id.strip()
                or question_id in seen
                or not isinstance(question, str) or not question.strip()
                or not isinstance(relevant_ids, list) or not relevant_ids
                or any(not isinstance(item, str) or not item.strip() for item in relevant_ids)
            ):
                raise ValueError(f"{path}:{line_number} 题目 ID、问题或证据 ID 无效")
            seen.add(question_id)
            questions.append(row)
    if not questions:
        raise ValueError(f"{path} 没有评测题目")
    return questions


def evaluate_batch(questions, methods=METHODS):
    from Vector_Database import (
        search_vectors, keyword_search, fuse_documents, rerank_documents,
    )

    details = {method: [] for method in methods}
    needs_fusion = "rrf" in methods or "rrf_rerank" in methods
    for row in questions:
        query = row["question"]
        try:
            rankings = {}
            if needs_fusion or "vector" in methods:
                rankings["vector"] = search_vectors(query, k=CANDIDATE_K)
            if needs_fusion or "bm25" in methods:
                rankings["bm25"] = keyword_search(query, k=CANDIDATE_K)
            if needs_fusion:
                rankings["rrf"] = fuse_documents(
                    rankings["vector"], rankings["bm25"], candidate_k=CANDIDATE_K
                )
            if "rrf_rerank" in methods:
                rankings["rrf_rerank"] = rerank_documents(
                    query, rankings["rrf"], top_n=5
                )
            for method in methods:
                details[method].append({
                    "id": row["id"],
                    "question": query,
                    "question_type": row.get("question_type"),
                    "relevant_ids": row["relevant_ids"],
                    **score_documents(rankings[method], row["relevant_ids"]),
                })
        except Exception as error:
            raise RuntimeError(f"{row['id']} 评测失败：{error}") from error

    return {
        "question_count": len(questions),
        "k": 5,
        "candidate_k": CANDIDATE_K,
        "methods": {
            method: {
                "recall_at_5": mean(row["recall_at_5"] for row in results),
                "mrr_at_5": mean(row["reciprocal_rank_at_5"] for row in results),
                "questions": results,
            }
            for method, results in details.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description="评测论文片段检索的 Recall@5 和 MRR@5")
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("retrieval_eval_v2.jsonl"))
    parser.add_argument("--method", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--limit", type=int, help="只评测前 N 题，用于验证评测流程")
    parser.add_argument("--output", type=Path, help="保存包含逐题结果的 JSON 文件")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须至少为 1")

    questions = load_questions(args.dataset)[:args.limit]
    report = evaluate_batch(questions, tuple(dict.fromkeys(args.method)))
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for result in report["methods"].values():
            del result["questions"]
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
