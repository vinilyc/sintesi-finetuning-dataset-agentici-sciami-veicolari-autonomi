# Decisions driven by the expert in the closed loop

Source: `learner.jsonl` of every episode (scripts/expert_share.py).
Expert = the model's answer was replaced by the expert action: invalid answer, prompt too long for the cache, or safety shield.

## Per run and scenario

| run | scenario | episode | decisions | model | expert | of which: invalid / prompt too long / shield | without </decision> | KPI |
|---|---|---|---|---|---|---|---|---|
| r0 (harness precedente) | unsignalized_intersection | 5 episodes | 14609 | 98.76 % | 1.24 % | 21 / 0 / 160 | 21 | - |
| v3 (harness precedente) | unsignalized_intersection | 1 episodes | 2242 | 97.99 % | 2.01 % | 2 / 0 / 43 | 2 | - |
| v3 | unsignalized_intersection | 1 episodes | 1893 | 99.84 % | 0.16 % | 1 / 0 / 2 | 1 | - |
| v4 | unsignalized_intersection | 1 episodes | 7066 | 90.31 % | 9.69 % | 423 / 260 / 2 | 380 | - |
| v5 | unsignalized_intersection | 1 episodes | 4858 | 99.05 % | 0.95 % | 45 / 0 / 1 | 45 | - |
| v6 | unsignalized_intersection | 1 episodes | 6095 | 99.03 % | 0.97 % | 58 / 0 / 1 | 54 | - |
| base | lane_merge | 1 episodes | 752 | 66.89 % | 33.11 % | 249 / 0 / 0 | 18 | - |
| r0 | lane_merge | 1 episodes | 752 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | - |
| v4 | lane_merge | 6 episodes | 16756 | 99.07 % | 0.93 % | 117 / 0 / 39 | 1 | - |
| r0 | adaptive_convoy | 1 episodes | 1564 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | - |
| v4 | adaptive_convoy | 6 episodes | 7369 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | - |

## Per episode

| run | scenario | episode | decisions | model | expert | of which: invalid / prompt too long / shield | without </decision> | KPI |
|---|---|---|---|---|---|---|---|---|
| r0 (harness precedente) | unsignalized_intersection | unsignalized_intersection_seed20000 | 4146 | 98.75 % | 1.25 % | 20 / 0 / 32 | 20 | time_loss_s 1533.8 |
| r0 (harness precedente) | unsignalized_intersection | unsignalized_intersection_seed20001 | 4175 | 99.11 % | 0.89 % | 1 / 0 / 36 | 1 | time_loss_s 1541.1 |
| r0 (harness precedente) | unsignalized_intersection | unsignalized_intersection_seed20002 | 1173 | 99.23 % | 0.77 % | 0 / 0 / 9 | 0 | time_loss_s 20.4 |
| r0 (harness precedente) | unsignalized_intersection | unsignalized_intersection_seed20003 | 1099 | 98.00 % | 2.00 % | 0 / 0 / 22 | 0 | time_loss_s 203.2 |
| r0 (harness precedente) | unsignalized_intersection | unsignalized_intersection_seed20004 | 4016 | 98.48 % | 1.52 % | 0 / 0 / 61 | 0 | time_loss_s 1111.5 |
| v3 (harness precedente) | unsignalized_intersection | unsignalized_intersection_seed20000 | 2242 | 97.99 % | 2.01 % | 2 / 0 / 43 | 2 | time_loss_s 325.1 |
| v3 | unsignalized_intersection | unsignalized_intersection_seed20000 | 1893 | 99.84 % | 0.16 % | 1 / 0 / 2 | 1 | time_loss_s 126.6 |
| v4 | unsignalized_intersection | unsignalized_intersection_seed20000 | 7066 | 90.31 % | 9.69 % | 423 / 260 / 2 | 380 | time_loss_s 3541.7 |
| v5 | unsignalized_intersection | unsignalized_intersection_seed20000 | 4858 | 99.05 % | 0.95 % | 45 / 0 / 1 | 45 | time_loss_s 2046.8 |
| v6 | unsignalized_intersection | unsignalized_intersection_seed20000 | 6095 | 99.03 % | 0.97 % | 58 / 0 / 1 | 54 | time_loss_s 2793.4 |
| base | lane_merge | lane_merge_seed20000 | 752 | 66.89 % | 33.11 % | 249 / 0 / 0 | 18 | time_loss_s 37.0 |
| r0 | lane_merge | lane_merge_seed20000 | 752 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | time_loss_s 39.2 |
| v4 | lane_merge | lane_merge_seed20000 | 762 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | time_loss_s 50.1 |
| v4 | lane_merge | lane_merge_seed20001 | 9509 | 98.36 % | 1.64 % | 117 / 0 / 39 | 1 | time_loss_s 4068.7 |
| v4 | lane_merge | lane_merge_seed20002 | 1618 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | time_loss_s 51.2 |
| v4 | lane_merge | lane_merge_seed20003 | 1237 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | time_loss_s 28.4 |
| v4 | lane_merge | lane_merge_seed20004 | 1866 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | time_loss_s 113.2 |
| v4 | lane_merge | lane_merge_seed20005 | 1764 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | time_loss_s 164.6 |
| r0 | adaptive_convoy | adaptive_convoy_seed20000 | 1564 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | gap_error_rms_m 0.559 |
| v4 | adaptive_convoy | adaptive_convoy_seed20000 | 1567 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | gap_error_rms_m 7.686 |
| v4 | adaptive_convoy | adaptive_convoy_seed20001 | 1266 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | gap_error_rms_m 7.776 |
| v4 | adaptive_convoy | adaptive_convoy_seed20002 | 1528 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | gap_error_rms_m 9.677 |
| v4 | adaptive_convoy | adaptive_convoy_seed20003 | 1070 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | gap_error_rms_m 7.068 |
| v4 | adaptive_convoy | adaptive_convoy_seed20004 | 926 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | gap_error_rms_m 12.128 |
| v4 | adaptive_convoy | adaptive_convoy_seed20005 | 1012 | 100.00 % | 0.00 % | 0 / 0 / 0 | 0 | gap_error_rms_m 6.013 |
