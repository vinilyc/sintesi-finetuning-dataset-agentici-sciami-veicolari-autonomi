# Validazione del ragionamento 1.8.0

Esito: **OK**

## 1. Stesse decisioni

- record confrontati: 552030; testo del ragionamento cambiato in 190238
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

Righe di train: 66628

### baseline_subset

- scenari: {'lane_merge': 3900, 'unsignalized_intersection': 5867, 'adaptive_convoy': 2233}
- token: {'answer_p50': 386, 'answer_p95': 633, 'answer_p99': 894, 'answer_max': 1409, 'answers_over_1024': 46, 'conversation_p50': 1505, 'conversation_max': 4484, 'conversations_over_4096': 16, 'cut_at_inference': 46, 'cut_at_inference_by_moment': {'unsignalized_intersection/ix_arrive_together': 3, 'unsignalized_intersection/ix_claim_missing': 5, 'unsignalized_intersection/ix_deadlock': 2, 'unsignalized_intersection/ix_emergency_ego': 1, 'unsignalized_intersection/ix_emergency_yield': 5, 'unsignalized_intersection/ix_legacy': 10, 'unsignalized_intersection/ix_unannounced_inside': 5, 'unsignalized_intersection/ix_waiting': 15}}

| scenario/momento | righe |
|---|---:|
| adaptive_convoy/cv_cut_in | 30 |
| adaptive_convoy/cv_hard_slowdown | 30 |
| adaptive_convoy/cv_join | 41 |
| adaptive_convoy/cv_v2v_lost | 25 |
| adaptive_convoy/cv_warned | 99 |
| adaptive_convoy/routine | 2008 |
| lane_merge/emergency_brake | 2 |
| lane_merge/lm_accepted | 50 |
| lane_merge/lm_gap_request | 20 |
| lane_merge/lm_lane_end | 209 |
| lane_merge/lm_merger_ahead | 164 |
| lane_merge/lm_no_answer | 8 |
| lane_merge/lm_promise | 157 |
| lane_merge/lm_refused | 10 |
| lane_merge/lm_stuck_merger | 82 |
| lane_merge/routine | 3198 |
| unsignalized_intersection/emergency_brake | 3 |
| unsignalized_intersection/ix_arrive_together | 493 |
| unsignalized_intersection/ix_cannot_stop | 20 |
| unsignalized_intersection/ix_claim_missing | 92 |
| unsignalized_intersection/ix_commit | 50 |
| unsignalized_intersection/ix_deadlock | 10 |
| unsignalized_intersection/ix_emergency_ego | 10 |
| unsignalized_intersection/ix_emergency_yield | 28 |
| unsignalized_intersection/ix_go_first | 103 |
| unsignalized_intersection/ix_legacy | 210 |
| unsignalized_intersection/ix_priority_conflict | 359 |
| unsignalized_intersection/ix_queue | 1150 |
| unsignalized_intersection/ix_queue_stop | 411 |
| unsignalized_intersection/ix_unannounced_inside | 235 |
| unsignalized_intersection/ix_waiting | 312 |
| unsignalized_intersection/ix_zone_free | 189 |
| unsignalized_intersection/routine | 2192 |

### new_subset

- scenari: {'adaptive_convoy': 2233, 'unsignalized_intersection': 5867, 'lane_merge': 3900}
- token: {'answer_p50': 445, 'answer_p95': 799, 'answer_p99': 928, 'answer_max': 1284, 'answers_over_1024': 16, 'conversation_p50': 1595, 'conversation_max': 4177, 'conversations_over_4096': 3, 'cut_at_inference': 16, 'cut_at_inference_by_moment': {'unsignalized_intersection/ix_arrive_together': 1, 'unsignalized_intersection/ix_claim_missing': 4, 'unsignalized_intersection/ix_deadlock': 1, 'unsignalized_intersection/ix_emergency_yield': 5, 'unsignalized_intersection/ix_legacy': 1, 'unsignalized_intersection/ix_waiting': 4}}

| scenario/momento | righe |
|---|---:|
| adaptive_convoy/cv_cut_in | 135 |
| adaptive_convoy/cv_hard_slowdown | 83 |
| adaptive_convoy/cv_join | 173 |
| adaptive_convoy/cv_v2v_lost | 261 |
| adaptive_convoy/cv_warned | 250 |
| adaptive_convoy/routine | 1331 |
| lane_merge/emergency_brake | 4 |
| lane_merge/lm_accepted | 114 |
| lane_merge/lm_declined | 22 |
| lane_merge/lm_gap_request | 250 |
| lane_merge/lm_lane_end | 259 |
| lane_merge/lm_merger_ahead | 250 |
| lane_merge/lm_no_answer | 117 |
| lane_merge/lm_promise | 250 |
| lane_merge/lm_refused | 88 |
| lane_merge/lm_stuck_merger | 223 |
| lane_merge/routine | 2323 |
| unsignalized_intersection/emergency_brake | 23 |
| unsignalized_intersection/ix_arrive_together | 503 |
| unsignalized_intersection/ix_cannot_stop | 203 |
| unsignalized_intersection/ix_claim_missing | 250 |
| unsignalized_intersection/ix_commit | 250 |
| unsignalized_intersection/ix_deadlock | 122 |
| unsignalized_intersection/ix_emergency_ego | 129 |
| unsignalized_intersection/ix_emergency_yield | 187 |
| unsignalized_intersection/ix_go_first | 250 |
| unsignalized_intersection/ix_legacy | 282 |
| unsignalized_intersection/ix_priority_conflict | 313 |
| unsignalized_intersection/ix_queue | 922 |
| unsignalized_intersection/ix_queue_stop | 319 |
| unsignalized_intersection/ix_unannounced_inside | 285 |
| unsignalized_intersection/ix_waiting | 373 |
| unsignalized_intersection/ix_zone_free | 250 |
| unsignalized_intersection/routine | 1206 |

