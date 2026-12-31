from src.evaluation.qa_metrics import aggregate, score
from src.evaluation.retrieval_metrics import score_ranking


def test_qa_and_retrieval():
    source = {"resume_id": "a", "page": 1, "quote": "Python"}
    other = {"resume_id": "b", "page": 1, "quote": "SQL"}
    pages = [("b", 2), ("b", 2), ("a", 1), ("b", 1)]
    retrieval = score_ranking([source, other, other], pages)
    assert retrieval == {"recall@3": 1, "mrr": 0.5}
    assert score_ranking([source], [("b", 1), ("b", 2), ("b", 3), ("a", 1)]) == {
        "recall@3": 0,
        "mrr": 0.25,
    }
    row = {"answerable": True, "answer": "Python", "citations": [source]}
    prediction = dict(
        row, answer="python!", citations=[source, dict(source, quote="Fabricated")]
    )
    result = score(row, prediction, pages, {"a": {"pages": ["Python"]}})
    refusal = {"answerable": False, "citations": []}
    rejected = score(refusal, refusal, [], {})
    metrics = aggregate([{"scores": r} for r in (result, rejected)])
    assert metrics["retrieval"]["questions"] == 1
    assert metrics["qa"]["citation_accuracy"] == 0.5
    assert metrics["qa"]["correct_refusal_rate"] == 1
    assert metrics["qa"]["answer_correctness"] is None
    missed = score(row, refusal, [], {})
    assert missed["retrieval"]["mrr"] == 0
    assert not score(refusal, prediction, [], {})["correct_refusal"]
