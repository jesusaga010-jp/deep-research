from frugal_dr.agents.cartesian import quote_supported, substitute, topo_levels

TEXT = "The Golden Gate Bridge, completed in 1937, spans the strait; it is painted International Orange."


class TestQuoteSupported:
    def test_exact(self):
        assert quote_supported("completed in 1937", TEXT)

    def test_case_and_punctuation_insensitive(self):
        assert quote_supported("GOLDEN GATE bridge -- completed, in 1937!", TEXT)

    def test_unsupported(self):
        assert not quote_supported("completed in 1938", TEXT)

    def test_empty_quote(self):
        assert not quote_supported("", TEXT)
        assert not quote_supported("...", TEXT)

    def test_long_quote_with_matching_window(self):
        quote = (
            "Reportedly, the Golden Gate Bridge completed in 1937 spans the strait "
            "and many other invented details follow here"
        )
        assert len(quote.split()) > 12
        assert quote_supported(quote, TEXT)

    def test_long_quote_without_window(self):
        quote = "one two three four five six seven eight nine ten eleven twelve thirteen"
        assert not quote_supported(quote, TEXT)

    def test_short_quote_needs_full_match(self):
        # 8+ matching words are not enough when the quote is <= 12 words
        assert not quote_supported("the strait it is painted International Orange and green", TEXT)


class TestSubstitute:
    def test_replaces_placeholders(self):
        out = substitute("Who is the spouse of {S1}, born in {S2}?", {"S1": "Ann", "S2": "Rome"})
        assert out == "Who is the spouse of Ann, born in Rome?"

    def test_repeated_and_unknown_left_alone(self):
        assert substitute("{S1} and {S1} and {S3}", {"S1": "x"}) == "x and x and {S3}"

    def test_no_facts(self):
        assert substitute("plain", {}) == "plain"


class TestTopoLevels:
    @staticmethod
    def ids(levels):
        return [[s["id"] for s in lvl] for lvl in levels]

    def test_levels(self):
        subqs = [
            {"id": "S1", "depends_on": []},
            {"id": "S2", "depends_on": ["S1"]},
            {"id": "S3", "depends_on": []},
            {"id": "S4", "depends_on": ["S2", "S3"]},
        ]
        assert self.ids(topo_levels(subqs)) == [["S1", "S3"], ["S2"], ["S4"]]

    def test_missing_dep_key_and_unknown_dep_ignored(self):
        subqs = [{"id": "S1"}, {"id": "S2", "depends_on": ["S99"]}]
        assert self.ids(topo_levels(subqs)) == [["S1", "S2"]]

    def test_cycle_is_broken(self):
        subqs = [
            {"id": "A", "depends_on": ["B"]},
            {"id": "B", "depends_on": ["A"]},
            {"id": "C", "depends_on": ["B"]},
        ]
        levels = self.ids(topo_levels(subqs))
        flat = [x for lvl in levels for x in lvl]
        assert sorted(flat) == ["A", "B", "C"]
        assert levels[0] == ["A"]

    def test_empty(self):
        assert topo_levels([]) == []
