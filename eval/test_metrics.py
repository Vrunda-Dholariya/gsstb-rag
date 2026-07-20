"""
test_metrics.py - Sanity-check the evaluation metrics themselves.

An evaluation is only trustworthy if it can FAIL. This feeds each metric
deliberately good and deliberately broken input and checks it reacts correctly.

Run with:  py -m eval.test_metrics
"""

from evaluate import is_refusal, retrieval_hit, citations_are_valid

passed = 0
failed = 0


def check(label, actual, expected):
    global passed, failed
    ok = actual == expected
    if ok:
        passed += 1
    else:
        failed += 1
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label}  (got {actual}, expected {expected})")


# --- fake retrieved chunks, as answer_question would return them -------------
CHUNKS = [
    {"source": "Std9_Science.pdf", "page": 153, "text": "..."},
    {"source": "Std9_Science.pdf", "page": 75, "text": "..."},
]

print("\n--- is_refusal ---")
check("detects a refusal",
      is_refusal("I could not find this information in the provided textbooks."),
      True)
check("detects a refusal regardless of case",
      is_refusal("I COULD NOT FIND THIS INFORMATION in the provided textbooks."),
      True)
check("does NOT flag a real answer",
      is_refusal("Photosynthesis is the process by which plants make food."),
      False)

print("\n--- retrieval_hit ---")
check("hit when the expected book was retrieved",
      retrieval_hit(CHUNKS, ["Std9_Science.pdf"]),
      True)
check("hit when ANY of several expected books matches",
      retrieval_hit(CHUNKS, ["Std10_Maths.pdf", "Std9_Science.pdf"]),
      True)
check("MISS when the expected book was not retrieved",
      retrieval_hit(CHUNKS, ["Std10_Maths.pdf"]),
      False)
check("MISS when nothing was retrieved",
      retrieval_hit([], ["Std9_Science.pdf"]),
      False)

print("\n--- citations_are_valid ---")
check("valid when the cited page was retrieved",
      citations_are_valid("Sources: Std9_Science.pdf (page 153)", CHUNKS),
      True)
check("valid when several cited pages were all retrieved",
      citations_are_valid("Sources: Std9_Science.pdf (page 153), Std9_Science.pdf (page 75)", CHUNKS),
      True)
check("INVALID when the page was never retrieved (hallucinated page)",
      citations_are_valid("Sources: Std9_Science.pdf (page 999)", CHUNKS),
      False)
check("INVALID when the book was never retrieved (hallucinated book)",
      citations_are_valid("Sources: Std12_ChemistryPart2.pdf (page 153)", CHUNKS),
      False)
check("INVALID if even one of several citations is wrong",
      citations_are_valid("Sources: Std9_Science.pdf (page 153), Std9_Science.pdf (page 999)", CHUNKS),
      False)
check("valid when there are no citations at all (e.g. a refusal)",
      citations_are_valid("I could not find this information in the provided textbooks.", CHUNKS),
      True)

print("\n" + "=" * 50)
print(f"{passed} passed, {failed} failed")
print("=" * 50)
