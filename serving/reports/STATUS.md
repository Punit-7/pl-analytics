# Weekly status

Last run: 2026-12-17T13:24:29+00:00

| Item | Value |
| --- | --- |
| Live model | `dc-2026-12-17-78dd3802` |
| Trained on results up to | 2026-12-14 |
| Data | 2050 matches, latest 3 days old |
| Predictions published | 230 |
| Gate | gain -0.0001 is below the required 0.001 |
| Matches scored so far | 100 |
| Model RPS | 0.2069 |
| Bookmaker RPS | 0.209 |
| Gap to bookmaker (lower is better) | -0.0021 |
| Headline picks correct | 0.49 |
| Calibration error | 0.0471 |

## Live performance

Level: **GREEN**

Judged on the last 100 scored matches.

| Check | Level | Detail |
| --- | --- | --- |
| vs_baseline | green | the model beats the freq baseline |
| vs_bookmaker | green | gap -0.0021; the limit is 0.02 |
| calibration | green | error 0.0471; the limit is 0.08 |

## Drift

| Column | PSI | Alert |
| --- | --- | --- |
| home_goals | 0.0586 | ok |
| away_goals | 0.0097 | ok |
| total_goals | 0.0322 | ok |
| result | 0.0123 | ok |

PSI compares the most recent matches with the matches before them.
The full Evidently report is attached to the workflow run as an artifact.
