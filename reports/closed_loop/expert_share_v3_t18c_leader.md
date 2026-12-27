# Decisions driven by the expert in the closed loop

Source: `learner.jsonl` of every episode (scripts/expert_share.py).
Expert = the model's answer was replaced by the expert action: invalid answer, prompt too long for the cache, or safety shield.

## Per run and scenario

| run | scenario | episode | decisions | model | expert | of which: invalid / prompt too long / shield | without </decision> | KPI |
|---|---|---|---|---|---|---|---|---|
| v3 | unsignalized_intersection | 3 episodes | 6806 | 99.16 % | 0.84 % | 49 / 0 / 8 | 49 | - |
| v3+t18c | unsignalized_intersection | 3 episodes | 7848 | 99.58 % | 0.42 % | 22 / 0 / 11 | 22 | - |
| v3+t18c+leader | unsignalized_intersection | 3 episodes | 11171 | 87.18 % | 12.82 % | 289 / 1132 / 11 | 288 | - |

## Per episode

| run | scenario | episode | decisions | model | expert | of which: invalid / prompt too long / shield | without </decision> | KPI |
|---|---|---|---|---|---|---|---|---|
| v3 | unsignalized_intersection | unsignalized_intersection_seed21000 | 3434 | 98.34 % | 1.66 % | 49 / 0 / 8 | 49 | time_loss_s 787.2 |
| v3 | unsignalized_intersection | unsignalized_intersection_seed21001 | 1718 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | time_loss_s 72.1 |
| v3 | unsignalized_intersection | unsignalized_intersection_seed21002 | 1654 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | time_loss_s 110.1 |
| v3+t18c | unsignalized_intersection | unsignalized_intersection_seed21000 | 3901 | 99.23 % | 0.77 % | 22 / 0 / 8 | 22 | time_loss_s 946.9 |
| v3+t18c | unsignalized_intersection | unsignalized_intersection_seed21001 | 2014 | 99.95 % | 0.05 % | 0 / 0 / 1 | 0 | time_loss_s 220.0 |
| v3+t18c | unsignalized_intersection | unsignalized_intersection_seed21002 | 1933 | 99.90 % | 0.10 % | 0 / 0 / 2 | 0 | time_loss_s 277.5 |
| v3+t18c+leader | unsignalized_intersection | unsignalized_intersection_seed21000 | 5982 | 77.38 % | 22.62 % | 215 / 1132 / 6 | 214 | time_loss_s 2077.5 |
| v3+t18c+leader | unsignalized_intersection | unsignalized_intersection_seed21001 | 1945 | 99.95 % | 0.05 % | 0 / 0 / 1 | 0 | time_loss_s 200.3 |
| v3+t18c+leader | unsignalized_intersection | unsignalized_intersection_seed21002 | 3244 | 97.60 % | 2.40 % | 74 / 0 / 4 | 74 | time_loss_s 1201.6 (stopped at 126.4 s: time_loss_s >= 1201.6) |
