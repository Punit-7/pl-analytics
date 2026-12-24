# Weekly status

Last run: 2026-12-24T14:03:52+00:00

| Item | Value |
| --- | --- |
| Live model | `dc-2026-12-24-78dd3802` |
| Trained on results up to | 2026-12-21 |
| Data | 2060 matches, latest 3 days old |
| Predictions published | 220 |
| Gate | gain -0.0003 is below the required 0.001 |
| Matches scored so far | 110 |
| Model RPS | 0.2051 |
| Bookmaker RPS | 0.206 |
| Gap to bookmaker (lower is better) | -0.0009 |
| Headline picks correct | 0.5 |
| Calibration error | 0.046 |

## Live performance

Level: **GREEN**

Judged on the last 100 scored matches.

| Check | Level | Detail |
| --- | --- | --- |
| vs_baseline | green | the model beats the freq baseline |
| vs_bookmaker | green | gap -0.0059; the limit is 0.02 |
| calibration | green | error 0.0501; the limit is 0.08 |

## Drift

| Column | PSI | Alert |
| --- | --- | --- |
| home_goals | 0.0399 | ok |
| away_goals | 0.0036 | ok |
| total_goals | 0.0365 | ok |
| result | 0.0142 | ok |

PSI compares the most recent matches with the matches before them.
The full Evidently report is attached to the workflow run as an artifact.
