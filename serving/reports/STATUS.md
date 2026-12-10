# Weekly status

Last run: 2026-12-10T23:02:38+00:00

| Item | Value |
| --- | --- |
| Live model | `dc-2026-12-10-78dd3802` |
| Trained on results up to | 2026-12-06 |
| Data | 2040 matches, latest 4 days old |
| Predictions published | 240 |
| Gate | gain 0.0000 is below the required 0.001 |
| Matches scored so far | 90 |
| Model RPS | 0.212 |
| Bookmaker RPS | 0.2097 |
| Gap to bookmaker (lower is better) | 0.0023 |
| Headline picks correct | 0.4778 |
| Calibration error | 0.0471 |

## Live performance

Level: **GREEN**

Judged on the last 90 scored matches.

| Check | Level | Detail |
| --- | --- | --- |
| vs_baseline | green | the model beats the freq baseline |
| vs_bookmaker | green | gap 0.0023; the limit is 0.02 |
| calibration | green | error 0.0471; the limit is 0.08 |

## Drift

| Column | PSI | Alert |
| --- | --- | --- |
| home_goals | 0.0213 | ok |
| away_goals | 0.0175 | ok |
| total_goals | 0.0338 | ok |
| result | 0.0143 | ok |

PSI compares the most recent matches with the matches before them.
The full Evidently report is attached to the workflow run as an artifact.
