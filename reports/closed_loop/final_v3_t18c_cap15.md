# Final evaluation (1 nominal + 2 with one edge case (simultaneous_arrival, heavy_traffic) + 0 random episodes per scenario, seeds from 21000)

Stop rule: a model episode stops when time_loss_s exceeds 5.0 x the experts' value on the same seed; its partial logs are kept.  Only its time_loss_s is a lower bound (marked >=); its other KPIs and task failures are the values at the stop (agents still on the road count as unfinished).

## unsignalized_intersection

Mean (median) per episode.

| model | agent collisions | task failures | agreement | time_loss_s | mean_delay_s | mean_agent_delay_s | near_misses |
|---|---|---|---|---|---|---|---|
| expert | 0 | 0 | - | 673.70 (240.20) | 16.51 (7.08) | 17.11 (6.72) | 2.33 (3) |
| phi3_cot_v3 | 4 | 9 | 0.799 | 323.13 (110.10) | 7.75 (3.10) | 7.80 (3.07) | 5.33 (5) |
| phi3_cot_v3_t18c | 0 | 0 | 0.800 | 481.47 (277.50) | 12.10 (8.25) | 11.89 (7.05) | 5.33 (5) |
| phi3_cot_v3_t18c_cap15 | 0 | 15 | 0.738 | 1121.83 (310.50) | 9.92 (9.16) | 10.16 (9.94) | 5.33 (5) |

Per episode.

| episode | edge cases | model | agent collisions | task failures | time_loss_s | mean_delay_s | mean_agent_delay_s | near_misses |
|---|---|---|---|---|---|---|---|---|
| unsignalized_intersection_seed21000 | - | expert | 0 | 0 | 1629.40 | 38.50 | 40.43 | 1 |
| unsignalized_intersection_seed21000 | - | phi3_cot_v3 | 3 | 7 | 787.20 | 18.37 | 18.51 | 8 |
| unsignalized_intersection_seed21000 | - | phi3_cot_v3_t18c | 0 | 0 | 946.90 | 22.28 | 22.46 | 2 |
| unsignalized_intersection_seed21000 | - | phi3_cot_v3_t18c_cap15 | 0 | 15 | 2837.60 | 14.22 | 13.78 | 3 |
| unsignalized_intersection_seed21001 | simultaneous_arrival | expert | 0 | 0 | 151.50 | 3.94 | 4.19 | 3 |
| unsignalized_intersection_seed21001 | simultaneous_arrival | phi3_cot_v3 | 0 | 0 | 72.10 | 1.79 | 1.81 | 5 |
| unsignalized_intersection_seed21001 | simultaneous_arrival | phi3_cot_v3_t18c | 0 | 0 | 220.00 | 5.76 | 6.15 | 9 |
| unsignalized_intersection_seed21001 | simultaneous_arrival | phi3_cot_v3_t18c_cap15 | 0 | 0 | 310.50 | 9.16 | 9.94 | 5 |
| unsignalized_intersection_seed21002 | heavy_traffic | expert | 0 | 0 | 240.20 | 7.08 | 6.72 | 3 |
| unsignalized_intersection_seed21002 | heavy_traffic | phi3_cot_v3 | 1 | 2 | 110.10 | 3.10 | 3.07 | 3 |
| unsignalized_intersection_seed21002 | heavy_traffic | phi3_cot_v3_t18c | 0 | 0 | 277.50 | 8.25 | 7.05 | 5 |
| unsignalized_intersection_seed21002 | heavy_traffic | phi3_cot_v3_t18c_cap15 | 0 | 0 | 217.40 | 6.38 | 6.75 | 8 |

Paired differences (candidate - reference, same seeds): mean [95 % interval], median, episodes where the candidate is better / worse.

| candidate | reference | KPI | mean [95 %] | median | better / worse |
|---|---|---|---|---|---|
| phi3_cot_v3 | expert | time_loss_s | -350.57 [-833.22, +132.09] | -130.10 | 3 / 0 |
| phi3_cot_v3 | expert | mean_delay_s | -8.75 [-19.95, +2.44] | -3.98 | 3 / 0 |
| phi3_cot_v3 | expert | mean_agent_delay_s | -9.32 [-21.69, +3.06] | -3.65 | 3 / 0 |
| phi3_cot_v3 | expert | near_misses | +3.00 [-1.08, +7.08] | +2.00 | 0 / 2 |
| phi3_cot_v3_t18c | expert | time_loss_s | -192.23 [-673.02, +288.55] | +37.30 | 1 / 2 |
| phi3_cot_v3_t18c | expert | mean_delay_s | -4.41 [-15.99, +7.17] | +1.17 | 1 / 2 |
| phi3_cot_v3_t18c | expert | mean_agent_delay_s | -5.23 [-17.75, +7.30] | +0.33 | 1 / 2 |
| phi3_cot_v3_t18c | expert | near_misses | +3.00 [+0.01, +5.99] | +2.00 | 0 / 3 |
| phi3_cot_v3_t18c | phi3_cot_v3 | time_loss_s | +158.33 [+147.22, +169.45] | +159.70 | 0 / 3 |
| phi3_cot_v3_t18c | phi3_cot_v3 | mean_delay_s | +4.34 [+3.55, +5.13] | +3.97 | 0 / 3 |
| phi3_cot_v3_t18c | phi3_cot_v3 | mean_agent_delay_s | +4.09 [+3.84, +4.34] | +3.98 | 0 / 3 |
| phi3_cot_v3_t18c | phi3_cot_v3 | near_misses | +0.00 [-5.99, +5.99] | +2.00 | 1 / 2 |
| phi3_cot_v3_t18c_cap15 | expert | time_loss_s | +448.13 [-303.80, +1200.07] | +159.00 | 1 / 2 |
| phi3_cot_v3_t18c_cap15 | expert | mean_delay_s | -6.59 [-24.25, +11.07] | -0.70 | 2 / 1 |
| phi3_cot_v3_t18c_cap15 | expert | mean_agent_delay_s | -6.96 [-26.53, +12.61] | +0.03 | 1 / 2 |
| phi3_cot_v3_t18c_cap15 | expert | near_misses | +3.00 [+1.04, +4.96] | +2.00 | 0 / 3 |
| phi3_cot_v3_t18c_cap15 | phi3_cot_v3 | time_loss_s | +798.70 [-430.21, +2027.61] | +238.40 | 0 / 3 |
| phi3_cot_v3_t18c_cap15 | phi3_cot_v3 | mean_delay_s | +2.17 [-4.44, +8.78] | +3.28 | 1 / 2 |
| phi3_cot_v3_t18c_cap15 | phi3_cot_v3 | mean_agent_delay_s | +2.36 [-5.03, +9.75] | +3.68 | 1 / 2 |
| phi3_cot_v3_t18c_cap15 | phi3_cot_v3 | near_misses | +0.00 [-5.66, +5.66] | +0.00 | 1 / 1 |
| phi3_cot_v3_t18c_cap15 | phi3_cot_v3_t18c | time_loss_s | +640.37 [-587.92, +1868.65] | +90.50 | 1 / 2 |
| phi3_cot_v3_t18c_cap15 | phi3_cot_v3_t18c | mean_delay_s | -2.18 [-8.67, +4.31] | -1.87 | 2 / 1 |
| phi3_cot_v3_t18c_cap15 | phi3_cot_v3_t18c | mean_agent_delay_s | -1.73 [-8.92, +5.46] | -0.30 | 2 / 1 |
| phi3_cot_v3_t18c_cap15 | phi3_cot_v3_t18c | near_misses | +0.00 [-4.08, +4.08] | +1.00 | 1 / 2 |
