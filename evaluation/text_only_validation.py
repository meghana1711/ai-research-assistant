import json
from pathlib import Path

from evaluation.qasper_ingestion import load_qasper


INPUT_FILE = Path(
    "evaluation/results/generation_valid.json"
)

OUTPUT_FILE = Path(
    "evaluation/results/generation_valid_text_only.json"
)


def requires_figure_or_table(answer_group) -> bool:
    """
    Return True if any answer annotation requires
    figure/table evidence.

    QASPER marks this evidence with 'FLOAT SELECTED'.
    """

    for annotation in answer_group["answer"]:

        answer = annotation

        # Unanswerable questions have no required evidence.
        if answer.get("unanswerable", False):
            continue

        for evidence in answer.get("evidence", []):
            if "FLOAT SELECTED" in evidence:
                return True

    return False


def main():

    # --------------------------------------------------
    # Load QASPER validation
    # --------------------------------------------------

    papers = load_qasper(
        split="validation",
        limit=None,
    )

    # --------------------------------------------------
    # Load our already-generated 1005 predictions
    # --------------------------------------------------

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        generated = json.load(f)

    prediction_lookup = {
        (
            result["paper_id"],
            result["question"].strip(),
        ): result
        for result in generated["results"]
    }

    kept_results = []

    total_questions = 0
    excluded_multimodal = 0
    missing_predictions = 0

    # --------------------------------------------------
    # Filter QASPER questions
    # --------------------------------------------------

    for paper in papers:

        questions = paper["qas"]["question"]
        answer_groups = paper["qas"]["answers"]

        for question, answer_group in zip(
            questions,
            answer_groups,
        ):

            total_questions += 1

            # Exclude questions requiring figure/table evidence.
            if requires_figure_or_table(answer_group):
                excluded_multimodal += 1
                continue

            key = (
                paper["id"],
                question.strip(),
            )

            prediction = prediction_lookup.get(key)

            if prediction is None:
                missing_predictions += 1
                continue

            kept_results.append(prediction)

    # --------------------------------------------------
    # Recalculate Answer F1
    # --------------------------------------------------

    if kept_results:
        answer_f1 = sum(
            result["f1"]
            for result in kept_results
        ) / len(kept_results)
    else:
        answer_f1 = 0.0

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("QASPER TEXT-ONLY VALIDATION")
    print("=" * 70)

    print(f"Total validation questions: {total_questions}")
    print(
        f"Excluded figure/table questions: "
        f"{excluded_multimodal}"
    )
    print(
        f"Text-only questions evaluated: "
        f"{len(kept_results)}"
    )
    print(
        f"Missing predictions: "
        f"{missing_predictions}"
    )
    print(
        f"Text-only Answer F1: "
        f"{answer_f1:.4f}"
    )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            {
                "split": "validation",
                "model": generated.get(
                    "model",
                    "qwen3:4b",
                ),
                "retrieval": generated.get(
                    "retrieval",
                    "hybrid_plus_reranker",
                ),
                "total_questions":
                    total_questions,
                "excluded_figure_table":
                    excluded_multimodal,
                "evaluated_questions":
                    len(kept_results),
                "answer_f1":
                    answer_f1,
                "results":
                    kept_results,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()