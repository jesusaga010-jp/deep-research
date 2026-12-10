from frugal_dr.config import FAST_MODEL
from frugal_dr.eval.judge import (
    AccuracyVerdict,
    CitationVerdicts,
    judge_accuracy,
    judge_citations,
)


class FakeLLM:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def chat_json(self, model, messages, schema, max_tokens=1500, **kw):
        self.calls.append(
            {"model": model, "messages": messages, "schema": schema, "max": max_tokens}
        )
        return self.result


def test_accuracy_correct():
    llm = FakeLLM(AccuracyVerdict(rationale="same entity", correct=True))
    out = judge_accuracy(llm, "Q?", "Paris", "paris", "long response")
    assert out == {"correct": True, "rationale": "same entity"}
    call = llm.calls[0]
    assert call["model"] == FAST_MODEL
    assert call["schema"] is AccuracyVerdict
    prompt = call["messages"][0]["content"]
    assert "Gold answer: Paris" in prompt and "Question: Q?" in prompt


def test_accuracy_incorrect():
    llm = FakeLLM(AccuracyVerdict(rationale="differs", correct=False))
    assert judge_accuracy(llm, "Q", "A", "B", "r")["correct"] is False


def test_accuracy_empty_prediction_short_circuits():
    llm = FakeLLM(AccuracyVerdict(correct=True))
    out = judge_accuracy(llm, "Q", "A", "   ", "r")
    assert out == {"correct": False, "rationale": "empty prediction"}
    assert llm.calls == []


def test_accuracy_response_truncated_to_tail():
    llm = FakeLLM(AccuracyVerdict(correct=True))
    judge_accuracy(llm, "Q", "A", "A", "HEAD" + "x" * 3000 + "TAIL")
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "TAIL" in prompt and "HEAD" not in prompt


REPORT = "Paris is in France [E1]. Berlin is in Germany [E2, E9]. Uncited sentence here."
EVIDENCE = {"E1": {"text": "Paris, France."}, "E2": {"text": "Berlin, Germany."}}


def verdicts(*pairs):
    return CitationVerdicts.model_validate({"verdicts": [{"n": n, "label": lb} for n, lb in pairs]})


def test_citations_labels_mapped():
    llm = FakeLLM(verdicts((1, "supported"), (2, "partial")))
    out = judge_citations(llm, REPORT, EVIDENCE)
    assert out == [
        {"claim": "Paris is in France.", "ids": ["E1"], "label": "supported"},
        {"claim": "Berlin is in Germany.", "ids": ["E2", "E9"], "label": "partial"},
    ]
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "[E1] Paris, France." in prompt
    assert "[E9] (missing)" in prompt
    assert llm.calls[0]["max"] == 200 + 60 * 2


def test_citations_missing_verdict_defaults_unsupported():
    llm = FakeLLM(verdicts((1, "supported")))
    out = judge_citations(llm, REPORT, EVIDENCE)
    assert [x["label"] for x in out] == ["supported", "unsupported"]


def test_citations_no_claims_short_circuits():
    llm = FakeLLM(verdicts())
    assert judge_citations(llm, "Nothing cited at all.", EVIDENCE) == []
    assert llm.calls == []


def test_citations_max_claims():
    report = " ".join(f"Fact {i} holds [E1]." for i in range(5))
    llm = FakeLLM(verdicts(*[(n, "supported") for n in range(1, 6)]))
    out = judge_citations(llm, report, EVIDENCE, max_claims=3)
    assert len(out) == 3
