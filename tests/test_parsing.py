import pytest

from frugal_dr.parsing import (
    extract_citations,
    extract_final_answer,
    extract_json,
    split_cited_claims,
)


class TestExtractJson:
    def test_plain(self):
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_fenced_json(self):
        assert extract_json('Here:\n```json\n{"a": [1, 2]}\n```\nbye') == {"a": [1, 2]}

    def test_fenced_without_language(self):
        assert extract_json('```\n{"a": 1}\n```') == {"a": 1}

    def test_prose_around(self):
        assert extract_json('Sure! The result is {"k": "v"} as requested.') == {"k": "v"}

    def test_nested_braces_inside_strings(self):
        text = 'prefix {"a": "x } y { z", "b": {"c": "}"}} suffix'
        assert extract_json(text) == {"a": "x } y { z", "b": {"c": "}"}}

    def test_escaped_quote_in_string(self):
        text = r'noise {"a": "he said \"}\" ok"} tail'
        assert extract_json(text) == {"a": 'he said "}" ok'}

    def test_array(self):
        assert extract_json("The list: [1, 2, 3] done") == [1, 2, 3]

    def test_top_level_array_plain(self):
        assert extract_json("[1, 2]") == [1, 2]

    @pytest.mark.parametrize("text", ["no json here", "", "{broken", None])
    def test_failure_raises(self, text):
        with pytest.raises(ValueError):
            extract_json(text)


class TestCitations:
    def test_single_and_multiple(self):
        assert extract_citations("A [E3]. B [E3, E7] and [E1].") == ["E3", "E7", "E1"]

    def test_dedupe_preserves_first_order(self):
        assert extract_citations("[E2] [E1] [E2, E1] [E5]") == ["E2", "E1", "E5"]

    def test_empty_and_none(self):
        assert extract_citations("") == []
        assert extract_citations(None) == []

    def test_ignores_non_evidence_brackets(self):
        assert extract_citations("see [1] and [Ex] and [E]") == []


class TestFinalAnswer:
    def test_answer_line(self):
        assert extract_final_answer("Reasoning...\nAnswer: Paris") == "Paris"

    def test_bold_answer(self):
        assert extract_final_answer("blah\n**Answer:** Jane Ballou") == "Jane Ballou"

    def test_final_answer_prefix(self):
        assert extract_final_answer("Final answer: 42") == "42"

    def test_inline_answer(self):
        assert extract_final_answer("It was long. Answer: Berlin") == "Berlin"

    def test_last_occurrence_wins(self):
        assert extract_final_answer("Answer: A\nmore\nAnswer: B") == "B"

    def test_fallback_last_line(self):
        assert extract_final_answer("first\n\nsecond line here\n\n") == "second line here"

    def test_citations_stripped(self):
        assert extract_final_answer("Answer: Paris [E3]") == "Paris"
        assert extract_final_answer("no marker\nLast bit [E1, E2]") == "Last bit"

    def test_empty(self):
        assert extract_final_answer("") == ""
        assert extract_final_answer(None) == ""


class TestSplitCitedClaims:
    def test_basic(self):
        text = "Paris is the capital of France [E1]. It is large. Berlin is in Germany [E2, E3]."
        assert split_cited_claims(text) == [
            ("Paris is the capital of France.", ["E1"]),
            ("Berlin is in Germany.", ["E2", "E3"]),
        ]

    def test_answer_line_excluded(self):
        text = "Fact one [E1].\nAnswer: something [E9]"
        claims = split_cited_claims(text)
        assert claims == [("Fact one.", ["E1"])]

    def test_empty(self):
        assert split_cited_claims("") == []
        assert split_cited_claims("No citations here.") == []

    def test_newline_separated(self):
        claims = split_cited_claims("- Alpha is first [E1]\n- Beta is second [E2]")
        assert [ids for _, ids in claims] == [["E1"], ["E2"]]
