# Final evaluation (1 nominal + 2 with one edge case (simultaneous_arrival, heavy_traffic) + 0 random episodes per scenario, seeds from 21000)

Stop rule: a model episode stops when time_loss_s exceeds 5.0 x the experts' value on the same seed; its partial logs are kept.  Only its time_loss_s is a lower bound (marked >=); its other KPIs and task failures are the values at the stop (agents still on the road count as unfinished).

## unsignalized_intersection

Mean (median) per episode.

| model | agent collisions | task failures | agreement | time_loss_s | mean_delay_s | mean_agent_delay_s | near_misses |
|---|---|---|---|---|---|---|---|
| expert | 0 | 0 | - | 673.70 (240.20) | 16.51 (7.08) | 17.11 (6.72) | 2.33 (3) |
| phi3_cot_v3 | 4 | 9 | 0.799 | 323.13 (110.10) | 7.75 (3.10) | 7.80 (3.07) | 5.33 (5) |
| phi3_cot_v3_t18c | 0 | 0 | 0.800 | 481.47 (277.50) | 12.10 (8.25) | 11.89 (7.05) | 5.33 (5) |
| phi3_cot_v3_t18c_leader | 0 | 12 | 0.633 | 1159.80 (1201.60) | 23.18 (22.91) | 24.31 (24.26) | 7.33 (7) |

Stopped by the stop rule: the means and the paired differences above include the values at the stop.  The stop KPI is a lower bound of what the full episode would give; the other KPIs are values at the stop, not bounds, and a paired difference between two stopped episodes says nothing:

- phi3_cot_v3_t18c_leader, unsignalized_intersection_seed21002: time_loss_s 1201.6 > 1201.0 at 126.4 s simulated

Per episode.

| episode | edge cases | model | agent collisions | task failures | time_loss_s | mean_delay_s | mean_agent_delay_s | near_misses |
|---|---|---|---|---|---|---|---|---|
| unsignalized_intersection_seed21000 | - | expert | 0 | 0 | 1629.40 | 38.50 | 40.43 | 1 |
| unsignalized_intersection_seed21000 | - | phi3_cot_v3 | 3 | 7 | 787.20 | 18.37 | 18.51 | 8 |
| unsignalized_intersection_seed21000 | - | phi3_cot_v3_t18c | 0 | 0 | 946.90 | 22.28 | 22.46 | 2 |
| unsignalized_intersection_seed21000 | - | phi3_cot_v3_t18c_leader | 0 | 4 | 2077.50 | 41.35 | 43.55 | 7 |
| unsignalized_intersection_seed21001 | simultaneous_arrival | expert | 0 | 0 | 151.50 | 3.94 | 4.19 | 3 |
| unsignalized_intersection_seed21001 | simultaneous_arrival | phi3_cot_v3 | 0 | 0 | 72.10 | 1.79 | 1.81 | 5 |
| unsignalized_intersection_seed21001 | simultaneous_arrival | phi3_cot_v3_t18c | 0 | 0 | 220.00 | 5.76 | 6.15 | 9 |
| unsignalized_intersection_seed21001 | simultaneous_arrival | phi3_cot_v3_t18c_leader | 0 | 0 | 200.30 | 5.27 | 5.11 | 8 |
| unsignalized_intersection_seed21002 | heavy_traffic | expert | 0 | 0 | 240.20 | 7.08 | 6.72 | 3 |
| unsignalized_intersection_seed21002 | heavy_traffic | phi3_cot_v3 | 1 | 2 | 110.10 | 3.10 | 3.07 | 3 |
| unsignalized_intersection_seed21002 | heavy_traffic | phi3_cot_v3_t18c | 0 | 0 | 277.50 | 8.25 | 7.05 | 5 |
| unsignalized_intersection_seed21002 | heavy_traffic | phi3_cot_v3_t18c_leader | 0 | 8 | >= 1201.60 | 22.91 | 24.26 | 7 |

Paired differences (candidate - reference, same seeds): mean [95 % t interval], median, episodes where the candidate is better / worse.

| candidate | reference | KPI | mean [95 %] | median | better / worse |
|---|---|---|---|---|---|
| phi3_cot_v3 | expert | time_loss_s | -350.57 [-1410.10, +708.97] | -130.10 | 3 / 0 |
| phi3_cot_v3 | expert | mean_delay_s | -8.75 [-33.33, +15.83] | -3.98 | 3 / 0 |
| phi3_cot_v3 | expert | mean_agent_delay_s | -9.32 [-36.48, +17.84] | -3.65 | 3 / 0 |
| phi3_cot_v3 | expert | near_misses | +3.00 [-5.96, +11.96] | +2.00 | 0 / 2 |
| phi3_cot_v3_t18c | expert | time_loss_s | -192.23 [-1247.67, +863.20] | +37.30 | 1 / 2 |
| phi3_cot_v3_t18c | expert | mean_delay_s | -4.41 [-29.83, +21.01] | +1.17 | 1 / 2 |
| phi3_cot_v3_t18c | expert | mean_agent_delay_s | -5.23 [-32.72, +22.26] | +0.33 | 1 / 2 |
| phi3_cot_v3_t18c | expert | near_misses | +3.00 [-3.57, +9.57] | +2.00 | 0 / 3 |
| phi3_cot_v3_t18c | phi3_cot_v3 | time_loss_s | +158.33 [+133.94, +182.73] | +159.70 | 0 / 3 |
| phi3_cot_v3_t18c | phi3_cot_v3 | mean_delay_s | +4.34 [+2.61, +6.08] | +3.97 | 0 / 3 |
| phi3_cot_v3_t18c | phi3_cot_v3 | mean_agent_delay_s | +4.09 [+3.55, +4.63] | +3.98 | 0 / 3 |
| phi3_cot_v3_t18c | phi3_cot_v3 | near_misses | +0.00 [-13.14, +13.14] | +2.00 | 1 / 2 |
| phi3_cot_v3_t18c_leader | expert | time_loss_s | +486.10 [-650.36, +1622.56] | +448.10 | 0 / 3 |
| phi3_cot_v3_t18c_leader | expert | mean_delay_s | +6.67 [-13.13, +26.47] | +2.85 | 0 / 3 |
| phi3_cot_v3_t18c_leader | expert | mean_agent_delay_s | +7.19 [-15.23, +29.62] | +3.12 | 0 / 3 |
| phi3_cot_v3_t18c_leader | expert | near_misses | +5.00 [+2.52, +7.48] | +5.00 | 0 / 3 |
| phi3_cot_v3_t18c_leader | phi3_cot_v3 | time_loss_s | +836.67 [-707.35, +2380.68] | +1091.50 | 0 / 3 |
| phi3_cot_v3_t18c_leader | phi3_cot_v3 | mean_delay_s | +15.42 [-10.57, +41.42] | +19.81 | 0 / 3 |
| phi3_cot_v3_t18c_leader | phi3_cot_v3 | mean_agent_delay_s | +16.51 [-12.31, +45.33] | +21.19 | 0 / 3 |
| phi3_cot_v3_t18c_leader | phi3_cot_v3 | near_misses | +2.00 [-4.57, +8.57] | +3.00 | 1 / 2 |
| phi3_cot_v3_t18c_leader | phi3_cot_v3_t18c | time_loss_s | +678.33 [-845.11, +2201.78] | +924.10 | 1 / 2 |
| phi3_cot_v3_t18c_leader | phi3_cot_v3_t18c | mean_delay_s | +11.08 [-14.41, +36.57] | +14.66 | 1 / 2 |
| phi3_cot_v3_t18c_leader | phi3_cot_v3_t18c | mean_agent_delay_s | +12.42 [-16.94, +41.78] | +17.21 | 1 / 2 |
| phi3_cot_v3_t18c_leader | phi3_cot_v3_t18c | near_misses | +2.00 [-5.45, +9.45] | +2.00 | 1 / 2 |
