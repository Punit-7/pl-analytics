# Weekly status

Last run: 2026-12-31T14:43:24+00:00

| Item | Value |
| --- | --- |
| Live model | `dc-2026-12-31-78dd3802` |
| Trained on results up to | 2026-12-30 |
| Data | 2080 matches, latest 1 days old |
| Predictions published | 200 |
| Gate | gain -0.0005 is below the required 0.001 |
| Matches scored so far | 130 |
| Model RPS | 0.203 |
| Bookmaker RPS | 0.2011 |
| Gap to bookmaker (lower is better) | 0.0019 |
| Headline picks correct | 0.5077 |
| Calibration error | 0.0442 |

## Live performance

Level: **GREEN**

Judged on the last 100 scored matches.

| Check | Level | Detail |
| --- | --- | --- |
| vs_baseline | green | the model beats the freq baseline |
| vs_bookmaker | green | gap -0.0073; the limit is 0.02 |
| calibration | green | error 0.0514; the limit is 0.08 |

## Drift

| Column | PSI | Alert |
| --- | --- | --- |
| home_goals | 0.0356 | ok |
| away_goals | 0.0144 | ok |
| total_goals | 0.0426 | ok |
| result | 0.0028 | ok |

PSI compares the most recent matches with the matches before them.
The full Evidently report is attached to the workflow run as an artifact.
