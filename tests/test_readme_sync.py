import pandas as pd
import pytest

from serving.readme_sync import sim_block, splice


def test_splice_replaces_only_between_markers_and_is_stable():
    text = "a\n<!-- x:start -->\nold\n<!-- x:end -->\nb\n"
    once = splice(text, "x", "new")
    assert once == "a\n<!-- x:start -->\nnew\n<!-- x:end -->\nb\n"
    assert splice(once, "x", "new") == once
    with pytest.raises(ValueError):
        splice(text, "missing", "new")


def test_sim_block_shows_top5_bottom3_and_date():
    teams = [f"T{i}" for i in range(10)]
    sim = pd.DataFrame(
        {
            "created_at": "2026-12-09T07:46:31",
            "team": teams,
            "exp_points": range(100, 0, -10),
            "p_title": 0.5,
            "p_top4": 0.25,
            "p_relegation": 0.0,
        }
    )
    out = sim_block(sim, 10000, (14, 14))
    assert "10,000 simulated seasons, as of 9 December 2026 (14 matches played" in out
    assert (
        "| T0 | 100.0 | 50.0% | 25.0% | 0.0% |" in out and "| T4 |" in out and "| T5 |" not in out
    )
    assert "| T7 |" in out and "| T9 |" in out and "| … |" in out
