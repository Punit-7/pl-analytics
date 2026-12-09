"""Keep the live parts of README.md in step with the latest run.

python -m serving.readme_sync     refresh the README; also called at the end of every run

Blocks between <!-- name:start --> and <!-- name:end --> are rewritten: the season
simulation table and the Power BI screenshot caption. The scoreboard and status blocks
have their own writers. The Power BI PDF is exported by hand, so its screenshots are only
re-rendered where pypdfium2 is installed (your machine, not the GitHub runner).
"""

import logging
import re
from datetime import date, datetime

import pandas as pd

from data.common.config import ROOT, load_settings

log = logging.getLogger(__name__)
README = ROOT / "README.md"
PDF = ROOT / "analytics" / "pl_stats_hub.pdf"
SHOTS = ["league_table.png", "TeamProfile.PNG", "match_centre.png", "history.png"]  # PDF page order


def splice(text: str, name: str, block: str) -> str:
    pat = re.compile(rf"(<!-- {name}:start -->).*?(<!-- {name}:end -->)", re.S)
    if not pat.search(text):
        raise ValueError(f"README.md has no <!-- {name}:start --> ... <!-- {name}:end --> markers")
    return pat.sub(lambda m: f"{m[1]}\n{block}\n{m[2]}", text)


def day(d: date) -> str:
    return f"{d.day} {d:%B %Y}"


def sim_block(sim: pd.DataFrame, n_sims: int, played: tuple[int, int] | None) -> str:
    """Top five and bottom three by expected points, as a markdown table."""
    sim = sim.sort_values("exp_points", ascending=False)
    as_of = day(datetime.fromisoformat(str(sim["created_at"].iloc[0])).date())
    note = ""
    if played:
        lo, hi = played
        note = f" ({lo if lo == hi else f'{lo}–{hi}'} matches played by each team)"
    row = lambda r: (  # noqa: E731
        f"| {r.team} | {r.exp_points:.1f} | {r.p_title:.1%} | {r.p_top4:.1%} "
        f"| {r.p_relegation:.1%} |"
    )
    rows = [row(r) for r in sim.head(5).itertuples()]
    rows += ["| … | | | | |"] + [row(r) for r in sim.tail(3).itertuples()]
    head = "| Team | Expected points | Title | Top four | Relegation |\n|---|---|---|---|---|"
    return f"{n_sims:,} simulated seasons, as of {as_of}{note}:\n\n{head}\n" + "\n".join(rows)


def played_range(season: str) -> tuple[int, int] | None:
    from serving.data import load_results  # no download: use the files on disk

    m = load_results(load_settings(), ingest=False)
    m = m[m["season"] == season]
    n = pd.concat([m["home_team"], m["away_team"]]).value_counts()
    return (int(n.min()), int(n.max())) if len(n) else None


def refresh_shots() -> str | None:
    """Re-render the four dashboard screenshots from the PDF; return its 'data as of' date."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        log.info("pypdfium2 not installed; dashboard screenshots left as they are")
        return None
    pdf = pdfium.PdfDocument(str(PDF))
    if len(pdf) != len(SHOTS):
        raise ValueError(f"{PDF.name} has {len(pdf)} pages, expected {len(SHOTS)}")
    for page, name in zip(pdf, SHOTS, strict=True):
        page.render(scale=2).to_pil().convert("RGB").save(ROOT / "docs" / name, optimize=True)
    m = re.search(
        r"Data as of \(UTC\)\s*(\d{1,2} \w{3} \d{4})", pdf[0].get_textpage().get_text_range()
    )
    return m[1] if m else None


def sync() -> None:
    """Never raises: a README problem must not fail a data run."""
    try:
        text = README.read_text(encoding="utf-8")
        s = load_settings()
        sims = sorted(
            (ROOT / "serving" / "predictions").glob("*/*_season_sim.csv"), key=lambda p: p.name
        )
        if sims:
            sim = pd.read_csv(sims[-1])
            played = None
            try:
                played = played_range(sim["season"].iloc[0])
            except Exception as e:  # no results on disk (e.g. the daily runner)
                log.info("Matches played not shown: %s", e)
            text = splice(text, "season-sim", sim_block(sim, s.serving["n_sims"], played))
        if PDF.exists() and (as_of := refresh_shots()):
            d = datetime.strptime(as_of, "%d %b %Y").date()
            text = splice(
                text,
                "dashboard",
                f"*Screenshots are exported from `analytics/pl_stats_hub.pdf`; "
                f"data as of {day(d)}.*",
            )
        README.write_text(text, encoding="utf-8")
        log.info("README.md refreshed")
    except Exception:
        log.exception("README refresh failed; README.md left unchanged")


if __name__ == "__main__":
    from data.common.logging_setup import setup_logging

    setup_logging(load_settings().logs)
    sync()
