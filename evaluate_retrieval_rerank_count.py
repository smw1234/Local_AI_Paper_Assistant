import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from evaluate_retrieval_depth import save_json
from evaluate_retrieval_weight import model_scores, score, summarize

ROOT = Path(__file__).resolve().parent
COUNTS = (5, 10, 15)
TIMING_IDS = ("Q001", "Q020", "Q038", "Q057", "Q076")


def run_reranking(questions, state, checkpoint):
    import torch
    from Vector_Database import db, get_reranker

    torch.set_num_threads(state["settings"]["torch_cpu_threads"])
    reranker = get_reranker()

    def load_texts(ids):
        stored = db._collection.get(ids=ids, include=["documents"])
        return dict(zip(stored["ids"], stored["documents"], strict=True))

    def evaluate(query, ids, texts):
        pairs = [[query, texts[cid]] for cid in ids]
        start = perf_counter()
        values = model_scores(reranker, pairs, torch)
        return dict(zip(ids, map(float, values), strict=True)), perf_counter() - start

    rows = state["questions"]
    for number, (key, question) in enumerate(questions.items(), 1):
        if key in rows:
            continue
        candidates = question["candidate_ids"]
        prefix = candidates[:10]
        scores, elapsed = evaluate(question["question"], prefix, load_texts(prefix))
        rankings = {}
        for count in COUNTS:
            selected = candidates[:count]
            ranked = (
                question["baseline_ranked_ids"] if count == 15
                else sorted(selected, key=scores.__getitem__, reverse=True)
            )
            rankings[str(count)] = {
                "candidate_ids": selected,
                **score(ranked, question["relevant_ids"]),
            }
        rows[key] = {
            "question": question["question"],
            "relevant_ids": question["relevant_ids"],
            "counts": rankings,
            "shared_top10_seconds": elapsed,
        }
        save_json(checkpoint, state)
        if number == 1 or number % 5 == 0 or number == len(questions):
            print(f"已完成 {number}/{len(questions)} 题，本题重排序 {elapsed:.2f} 秒", flush=True)

    timings = state["timing"]
    for position, key in enumerate(TIMING_IDS):
        if key in timings:
            continue
        question = questions[key]
        candidates = question["candidate_ids"]
        texts = load_texts(candidates)
        offset = position % len(COUNTS)
        timing_row = {}
        for count in COUNTS[offset:] + COUNTS[:offset]:
            prefix = candidates[:count]
            scores, elapsed = evaluate(question["question"], prefix, texts)
            ranked = sorted(prefix, key=scores.__getitem__, reverse=True)[:5]
            expected = rows[key]["counts"][str(count)]["ranked_ids"]
            if ranked != expected:
                raise ValueError(f"{key} 的 {count} 条独立重排序与原排名不一致")
            timing_row[str(count)] = elapsed
        timings[key] = timing_row
        save_json(checkpoint, state)
        print(f"{key} 三档独立计时完成", flush=True)


def main():
    parser = argparse.ArgumentParser(description="比较送入重排序的 5、10、15 条候选")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "retrieval_rerank_count_experiment")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "retrieval_weight_experiment/results.json"
    baseline = json.loads(source.read_bytes())
    if baseline["selected_weight"] != "1:1" or baseline["settings"]["recall_depth"] != 35:
        raise ValueError("上一轮配置与本实验所用的召回深度或权重不一致")
    questions = {}
    for key, row in baseline["questions"].items():
        variant = row["weights"]["1:1"]
        candidates = variant["candidate_ids"]
        if len(candidates) != 15 or len(set(candidates)) != 15:
            raise ValueError(f"{key} 缺少 15 个互异的融合候选")
        questions[key] = {
            "question": row["question"],
            "relevant_ids": row["relevant_ids"],
            "candidate_ids": candidates,
            "baseline_ranked_ids": variant["rrf_rerank"]["ranked_ids"],
        }
    if len(questions) != 76 or not set(TIMING_IDS).issubset(questions):
        raise ValueError("评测题集不完整")
    settings = {
        "recall_depth": 35,
        "weights": [1, 1],
        "rrf_constant": 60,
        "rerank_counts": list(COUNTS),
        "score_at": 5,
        "model": "BAAI/bge-reranker-v2-m3",
        "use_fp16": False,
        "torch_cpu_threads": 4,
        "timing_ids": list(TIMING_IDS),
        "input_sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                source, Path(__file__), ROOT / "evaluate_retrieval.py",
                ROOT / "evaluate_retrieval_weight.py", ROOT / "Vector_Database.py",
            )
        },
    }
    checkpoint = output / "checkpoint.json"
    state = {"settings": settings, "questions": {}, "timing": {}}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_bytes())
        if state["settings"] != settings:
            raise ValueError("检查点配置与本次实验不一致，请使用新的输出目录")
    rows = state["questions"]
    timings = state["timing"]
    print(f"已保存 {len(rows)}/{len(questions)} 题", flush=True)
    if len(rows) < len(questions) or len(timings) < len(TIMING_IDS):
        run_reranking(questions, state, checkpoint)

    summary = {}
    for count in COUNTS:
        key = str(count)
        summary[key] = {
            **summarize([row["counts"][key] for row in rows.values()]),
            "median_sample_rerank_seconds": median(row[key] for row in timings.values()),
        }
    selected = max(COUNTS, key=lambda count: (
        summary[str(count)]["recall_at_5"],
        summary[str(count)]["mrr_at_5"],
        -summary[str(count)]["median_sample_rerank_seconds"],
        -count,
    ))
    report = {
        **state,
        "question_count": len(rows),
        "selected_rerank_count": selected,
        "summary": summary,
        "selection_rule": "依次比较 Recall@5、MRR@5、较短抽样耗时和较少候选",
        "timing_scope": "五道固定题的预热后独立重排序耗时。不含模型加载、Chroma 读取、召回与融合。",
        "extra_embedding_calls": 0,
    }
    save_json(output / "results.json", report)
    print(json.dumps({"selected_rerank_count": selected, "summary": summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
