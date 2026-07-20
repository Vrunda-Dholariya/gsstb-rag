"""
evaluate.py - Measure how well the RAG system actually performs.

Run with:   py evaluate.py

Metrics
-------
1. Retrieval hit rate  - for answerable questions, did we retrieve the right textbook?
2. Refusal accuracy    - for unanswerable questions, did we correctly refuse?
3. False refusal rate  - did we wrongly refuse a question we COULD answer?
4. Citation validity   - is every cited page one we actually retrieved (not invented)?
"""

import json
import re

from src.generator import answer_question

REFUSAL_MARKER = "could not find this information"
CITATION_PATTERN = re.compile(r"([\w\-]+\.pdf)\s*\(\s*page[s]?\s*(\d+)", re.IGNORECASE)

QUESTIONS_PATH = "eval/questions.json"
RESULTS_PATH = "eval/results.json"


def load_questions(path=QUESTIONS_PATH):
    """Read the test questions from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_results(records, path=RESULTS_PATH):
    """Write the full run to disk so results can be inspected later."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def is_refusal(answer):
    """True if the model said it could not find the information."""
    return REFUSAL_MARKER in answer.lower()


def retrieval_hit(chunks, expected_sources):
    """True if any retrieved chunk came from any of the expected textbooks."""
    retrieved = {chunk["source"] for chunk in chunks}
    return bool(retrieved & set(expected_sources))


def citations_are_valid(answer, chunks):
    """
    True if every (file, page) cited in the answer was actually retrieved.

    Catches hallucinated citations - the model inventing a page number that
    was never in its context.
    """
    cited = {
        (source, int(page))
        for source, page in CITATION_PATTERN.findall(answer)
    }

    if not cited:
        return True                      # nothing cited, nothing to verify

    retrieved = {(chunk["source"], int(chunk["page"])) for chunk in chunks}
    return cited.issubset(retrieved)


# ---------------------------------------------------------------------------
# Main evaluation loop (plumbing - already written)
# ---------------------------------------------------------------------------

def evaluate():
    questions = load_questions()
    records = []

    for item in questions:
        print(f"[{item['id']:>2}] {item['question']}")

        answer, chunks, search_query = answer_question(item["question"])

        refused = is_refusal(answer)
        record = {
            "id": item["id"],
            "question": item["question"],
            "answerable": item["answerable"],
            "answer": answer,
            "refused": refused,
            "retrieved_sources": sorted({c["source"] for c in chunks}),
            "citations_valid": citations_are_valid(answer, chunks),
        }

        if item["answerable"]:
            record["retrieval_hit"] = retrieval_hit(chunks, item["expected_sources"])
        else:
            record["retrieval_hit"] = None

        records.append(record)

    report(records)
    save_results(records)
    return records


def report(records):
    """Print the summary table."""
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]

    hits = sum(1 for r in answerable if r["retrieval_hit"])
    correct_refusals = sum(1 for r in unanswerable if r["refused"])
    false_refusals = sum(1 for r in answerable if r["refused"])
    valid_citations = sum(1 for r in records if r["citations_valid"])

    def pct(part, whole):
        return f"{(part / whole * 100):.0f}%" if whole else "n/a"

    print("\n" + "=" * 62)
    print("EVALUATION SUMMARY")
    print("=" * 62)
    print(f"Answerable questions   : {len(answerable)}")
    print(f"Unanswerable questions : {len(unanswerable)}")
    print("-" * 62)
    print(f"Retrieval hit rate     : {hits}/{len(answerable)}  ({pct(hits, len(answerable))})")
    print(f"Correct refusals       : {correct_refusals}/{len(unanswerable)}  ({pct(correct_refusals, len(unanswerable))})")
    print(f"False refusals         : {false_refusals}/{len(answerable)}  ({pct(false_refusals, len(answerable))})")
    print(f"Valid citations        : {valid_citations}/{len(records)}  ({pct(valid_citations, len(records))})")
    print("=" * 62)

    failures = [r for r in records
                if (r["answerable"] and (not r["retrieval_hit"] or r["refused"]))
                or (not r["answerable"] and not r["refused"])
                or (not r["citations_valid"])]

    if failures:
        print("\nFAILURES TO INVESTIGATE:")
        for r in failures:
            print(f"  [{r['id']}] {r['question']}")
            print(f"       refused={r['refused']}  hit={r['retrieval_hit']}  "
                  f"citations_valid={r['citations_valid']}")
    else:
        print("\nNo failures. All checks passed.")


if __name__ == "__main__":
    evaluate()
