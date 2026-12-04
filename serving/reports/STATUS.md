# Weekly status

Last run: 2026-12-04T06:43:36+00:00

| Item | Value |
| --- | --- |
| Live model | `dc-2026-12-04-78dd3802` |
| Trained on results up to | 2026-12-02 |
| Data | 2029 matches, latest 2 days old |
| Predictions published | 251 |
| Gate | gain 0.0002 is below the required 0.001 |
| Matches scored so far | 79 |
| Model RPS | 0.2145 |
| Bookmaker RPS | 0.2064 |
| Gap to bookmaker (lower is better) | 0.0081 |
| Headline picks correct | 0.519 |
| Calibration error | 0.0317 |

## Live performance

Level: **GREEN**

Judged on the last 79 scored matches.

| Check | Level | Detail |
| --- | --- | --- |
| vs_baseline | green | the model beats the freq baseline |
| vs_bookmaker | green | gap 0.0080; the limit is 0.02 |
| calibration | green | error 0.0317; the limit is 0.08 |

## Drift

| Column | PSI | Alert |
| --- | --- | --- |
| home_goals | 0.0188 | ok |
| away_goals | 0.019 | ok |
| total_goals | 0.0294 | ok |
| result | 0.0169 | ok |

PSI compares the most recent matches with the matches before them.
The full Evidently report is attached to the workflow run as an artifact.
