# Validazione del ragionamento 1.9.0

Esito: **OK**

## 1. Stesse decisioni

- record confrontati: 552030; testo del ragionamento cambiato in 31027
- altri campi diversi: nessuno; metadati diversi: 0

## 2-3. Testi nuovi ricalcolati

- conflicting_claims: 65938
- follow_lines: 149138
- free_claims: 56981
- grouped_claims: 61217
- side_maps: 40857
- yield_decisions_with_line: 11687
- yield_lines: 11716

## 4. Momenti e lunghezze

Righe di train: 68199

### baseline_subset

- scenari: {'adaptive_convoy': 1521, 'lane_merge': 2299, 'unsignalized_intersection': 8180}
- token: {'answer_p50': 452, 'answer_p95': 810, 'answer_p99': 928, 'answer_max': 1338, 'answers_over_1024': 20, 'conversation_p50': 1706, 'conversation_max': 4137, 'conversations_over_4096': 2, 'cut_at_inference': 20, 'cut_at_inference_by_moment': {'unsignalized_intersection/ix_arrive_together': 1, 'unsignalized_intersection/ix_claim_missing': 5, 'unsignalized_intersection/ix_emergency_yield': 3, 'unsignalized_intersection/ix_legacy': 3, 'unsignalized_intersection/ix_unannounced_inside': 1, 'unsignalized_intersection/ix_waiting': 7}}

| scenario/momento | righe |
|---|---:|
| adaptive_convoy/cv_cut_in | 23 |
| adaptive_convoy/cv_hard_slowdown | 13 |
| adaptive_convoy/cv_join | 26 |
| adaptive_convoy/cv_v2v_lost | 228 |
| adaptive_convoy/cv_warned | 75 |
| adaptive_convoy/routine | 1156 |
| lane_merge/emergency_brake | 1 |
| lane_merge/lm_accepted | 24 |
| lane_merge/lm_declined | 2 |
| lane_merge/lm_gap_request | 38 |
| lane_merge/lm_lane_end | 187 |
| lane_merge/lm_merger_ahead | 79 |
| lane_merge/lm_no_answer | 20 |
| lane_merge/lm_promise | 88 |
| lane_merge/lm_refused | 15 |
| lane_merge/lm_stuck_merger | 51 |
| lane_merge/routine | 1794 |
| unsignalized_intersection/emergency_brake | 4 |
| unsignalized_intersection/ix_arrive_together | 828 |
| unsignalized_intersection/ix_cannot_stop | 34 |
| unsignalized_intersection/ix_claim_missing | 325 |
| unsignalized_intersection/ix_commit | 112 |
| unsignalized_intersection/ix_deadlock | 28 |
| unsignalized_intersection/ix_emergency_ego | 26 |
| unsignalized_intersection/ix_emergency_yield | 61 |
| unsignalized_intersection/ix_go_first | 193 |
| unsignalized_intersection/ix_legacy | 467 |
| unsignalized_intersection/ix_priority_conflict | 523 |
| unsignalized_intersection/ix_queue | 1531 |
| unsignalized_intersection/ix_queue_stop | 535 |
| unsignalized_intersection/ix_unannounced_inside | 474 |
| unsignalized_intersection/ix_waiting | 649 |
| unsignalized_intersection/ix_zone_free | 396 |
| unsignalized_intersection/routine | 1994 |

### new_subset

- scenari: {'lane_merge': 3900, 'unsignalized_intersection': 5867, 'adaptive_convoy': 2233}
- token: {'answer_p50': 435, 'answer_p95': 795, 'answer_p99': 933, 'answer_max': 1137, 'answers_over_1024': 21, 'conversation_p50': 1595, 'conversation_max': 4215, 'conversations_over_4096': 6, 'cut_at_inference': 21, 'cut_at_inference_by_moment': {'unsignalized_intersection/ix_claim_missing': 6, 'unsignalized_intersection/ix_deadlock': 2, 'unsignalized_intersection/ix_emergency_yield': 8, 'unsignalized_intersection/ix_legacy': 1, 'unsignalized_intersection/ix_waiting': 4}}

| scenario/momento | righe |
|---|---:|
| adaptive_convoy/cv_cut_in | 135 |
| adaptive_convoy/cv_hard_slowdown | 83 |
| adaptive_convoy/cv_join | 173 |
| adaptive_convoy/cv_v2v_lost | 250 |
| adaptive_convoy/cv_warned | 250 |
| adaptive_convoy/routine | 1342 |
| lane_merge/emergency_brake | 4 |
| lane_merge/lm_accepted | 114 |
| lane_merge/lm_declined | 22 |
| lane_merge/lm_gap_request | 250 |
| lane_merge/lm_lane_end | 250 |
| lane_merge/lm_merger_ahead | 250 |
| lane_merge/lm_no_answer | 117 |
| lane_merge/lm_no_gap | 500 |
| lane_merge/lm_promise | 250 |
| lane_merge/lm_refused | 88 |
| lane_merge/lm_stuck_merger | 223 |
| lane_merge/routine | 1832 |
| unsignalized_intersection/emergency_brake | 23 |
| unsignalized_intersection/ix_arrive_together | 284 |
| unsignalized_intersection/ix_cannot_stop | 203 |
| unsignalized_intersection/ix_claim_missing | 250 |
| unsignalized_intersection/ix_commit | 250 |
| unsignalized_intersection/ix_deadlock | 122 |
| unsignalized_intersection/ix_emergency_ego | 129 |
| unsignalized_intersection/ix_emergency_yield | 187 |
| unsignalized_intersection/ix_go_first | 250 |
| unsignalized_intersection/ix_legacy | 250 |
| unsignalized_intersection/ix_priority_conflict | 250 |
| unsignalized_intersection/ix_queue | 894 |
| unsignalized_intersection/ix_queue_stop | 347 |
| unsignalized_intersection/ix_unannounced_inside | 250 |
| unsignalized_intersection/ix_waiting | 250 |
| unsignalized_intersection/ix_zone_free | 250 |
| unsignalized_intersection/routine | 1678 |

