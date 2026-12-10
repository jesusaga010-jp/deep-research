from frugal_dr.cache import Cache, make_key


def test_make_key_stable_under_key_order():
    a = {"x": 1, "y": [1, 2], "z": {"p": 1, "q": 2}}
    b = {"z": {"q": 2, "p": 1}, "y": [1, 2], "x": 1}
    assert make_key(a) == make_key(b)


def test_make_key_differs_for_different_payloads():
    assert make_key({"a": 1}) != make_key({"a": 2})
    assert make_key([1, 2]) != make_key([2, 1])


def test_roundtrip(tmp_path):
    c = Cache(tmp_path / "c.db")
    assert c.get("ns", "k") is None
    c.set("ns", "k", {"a": [1, 2], "b": "é"})
    assert c.get("ns", "k") == {"a": [1, 2], "b": "é"}
    c.set("ns", "k", "new")
    assert c.get("ns", "k") == "new"
    assert c.count() == 1
    c.close()


def test_persists_across_instances(tmp_path):
    c = Cache(tmp_path / "c.db")
    c.set("ns", "k", 5)
    c.close()
    assert Cache(tmp_path / "c.db").get("ns", "k") == 5


def test_namespaces_isolated(tmp_path):
    c = Cache(tmp_path / "c.db")
    c.set("a", "k", 1)
    c.set("b", "k", 2)
    assert c.get("a", "k") == 1
    assert c.get("b", "k") == 2
    assert c.count("a") == 1
    assert c.count() == 2
    assert c.get("c", "k") is None


def test_read_disabled_still_writes(tmp_path):
    c = Cache(tmp_path / "c.db", read_enabled=False)
    c.set("ns", "k", 1)
    assert c.get("ns", "k") is None
    assert c.count() == 1
    c.read_enabled = True
    assert c.get("ns", "k") == 1
