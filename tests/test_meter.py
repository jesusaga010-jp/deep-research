from frugal_dr import meter


def test_metered_accumulates_and_resets():
    with meter.metered() as m:
        meter.current().add_llm(
            "m",
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
            0.5,
            1.0,
            cached=False,
        )
        meter.current().add_llm("m", {}, 0.25, 0.5, cached=True)
        meter.current().add_search(0.001, 0.2, cached=False)
        meter.current().add_embed(7, 0.1, cached=False)
        meter.current().add_fetch(cached=True)
    d = m.to_dict()
    assert d["llm_calls"] == 2
    assert d["prompt_tokens"] == 10
    assert d["reasoning_tokens"] == 2
    assert d["cache_hits"] == 2
    assert d["cost_usd"] == 0.85
    assert d["search_calls"] == 1
    assert d["embed_tokens"] == 7
    assert d["by_model"] == {"m": 0.75}
    assert "_lock" not in d
    # outside the block, a throwaway meter is returned
    assert meter.current() is not m
