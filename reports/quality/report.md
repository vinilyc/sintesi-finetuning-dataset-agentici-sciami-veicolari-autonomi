# Report di qualità del dataset

> Generato da `scripts/validate_dataset.py` (stage DVC `validate`). Non modificare a mano.

**Esito: SUPERATO** — 38/38 controlli superati.

## 1. Composizione

| scenario | episodi | decisioni grezze | dopo riduzione ridondanza | train | val | test |
| --- | --- | --- | --- | --- | --- | --- |
| Convoglio adattivo | 100 | 115,076 | 55,242 | 8,265 | 7,164 | 5,813 |
| Fusione di corsie | 100 | 234,501 | 131,617 | 12,857 | 16,169 | 11,901 |
| Incrocio senza semaforo | 100 | 202,453 | 104,975 | 45,506 | 13,896 | 14,949 |

Formati: `instruct`, `cot`; split per episodio {'train': 0.8, 'val': 0.1, 'test': 0.1} (seed 42); bilanciamento del train a 3000 campioni per (scenario, manovra, momento).

## 2. Controlli (quality gate)

| controllo | valore | soglia | esito |
| --- | --- | --- | --- |
| `raw.overall.completeness.schema_valid_rate` | 1 | min 1.0 | ok |
| `raw.overall.completeness.metadata_consistency_rate` | 1 | min 1.0 | ok |
| `raw.overall.completeness.outcome_coverage` | 1 | min 1.0 | ok |
| `raw.overall.completeness.reasoning_core_steps_rate` | 1 | min 1.0 | ok |
| `raw.per_scenario.adaptive_convoy.completeness.maneuver_coverage` | 1 | min 1.0 | ok |
| `raw.per_scenario.lane_merge.completeness.maneuver_coverage` | 1 | min 1.0 | ok |
| `raw.per_scenario.unsignalized_intersection.completeness.maneuver_coverage` | 1 | min 1.0 | ok |
| `raw.per_scenario.adaptive_convoy.completeness.edge_case_coverage_min` | 22 | min 8 | ok |
| `raw.per_scenario.lane_merge.completeness.edge_case_coverage_min` | 15 | min 8 | ok |
| `raw.per_scenario.unsignalized_intersection.completeness.edge_case_coverage_min` | 14 | min 8 | ok |
| `raw.overall.consistency.best_option_rate` | 1 | min 1.0 | ok |
| `raw.overall.consistency.longitudinal_semantics_rate` | 0.9998 | min 0.999 | ok |
| `raw.overall.consistency.risk_ttc_consistency_rate` | 1 | min 1.0 | ok |
| `raw.overall.consistency.decide_text_rate` | 1 | min 1.0 | ok |
| `raw.overall.consistency.sender_consistency_rate` | 1 | min 1.0 | ok |
| `raw.overall.consistency.protocol_reply_validity_rate` | 1 | min 1.0 | ok |
| `raw.per_scenario.adaptive_convoy.consistency.longitudinal_outcome_agreement_rate` | 0.9957 | min 0.97 | ok |
| `raw.per_scenario.lane_merge.consistency.longitudinal_outcome_agreement_rate` | 0.9992 | min 0.97 | ok |
| `raw.per_scenario.unsignalized_intersection.consistency.longitudinal_outcome_agreement_rate` | 0.9979 | min 0.97 | ok |
| `raw.overall.consistency.lane_change_outcome_agreement_rate` | 0.9745 | min 0.7 | ok |
| `raw.overall.consistency.collision_free_rate` | 1 | min 1.0 | ok |
| `raw.overall.consistency.episodes_with_agent_collisions` | 0 | max 0 | ok |
| `raw.overall.realism.speed_within_limit_rate` | 0.9978 | min 0.99 | ok |
| `raw.overall.realism.accel_plausible_rate` | 1 | min 0.999 | ok |
| `raw.overall.realism.implied_accel_plausible_rate` | 1 | min 0.999 | ok |
| `raw.overall.realism.negative_lane_gaps` | 0 | max 0 | ok |
| `raw.overall.realism.unsafe_headway_rate` | 0.0007 | max 0.02 | ok |
| `processed.splits.train.maneuver_entropy` | 0.8367 | min 0.6 | ok |
| `processed.splits.train.scenario_maneuver_entropy.adaptive_convoy` | 0.5919 | min 0.5 | ok |
| `processed.splits.train.scenario_maneuver_entropy.lane_merge` | 0.8252 | min 0.5 | ok |
| `processed.splits.train.scenario_maneuver_entropy.unsignalized_intersection` | 0.8859 | min 0.5 | ok |
| `processed.leakage_episodes` | 0 | max 0 | ok |
| `processed.train_test_prompt_overlap` | 0 | max 0.0 | ok |
| `processed.answer_parse_rate` | 1 | min 1.0 | ok |
| `processed_by_format.instruct.answer_parse_rate` | 1 | min 1.0 | ok |
| `processed_by_format.cot.answer_parse_rate` | 1 | min 1.0 | ok |
| `processed.splits.train.duplicate_prompt_rate` | 0 | max 0.001 | ok |
| `processed.sample_tokens_estimate.p95` | 1,835 | max 2048 | ok |

## 3. Completezza

| metrica | Convoglio adattivo | Fusione di corsie | Incrocio senza semaforo | totale |
| --- | --- | --- | --- | --- |
| `n_episodes` | 100 | 100 | 100 | 300 |
| `n_records` | 115,076 | 234,501 | 202,453 | 552,030 |
| `schema_valid_rate` | 1 | 1 | 1 | 1 |
| `metadata_consistency_rate` | 1 | 1 | 1 | 1 |
| `outcome_coverage` | 1 | 1 | 1 | 1 |
| `reasoning_core_steps_rate` | 1 | 1 | 1 | 1 |
| `maneuver_coverage` | 1 | 1 | 1 | n/d |
| `edge_case_coverage_min` | 22 | 15 | 14 | n/d |
| `communication_rate` | 0.9898 | 0.212 | 0.908 | 0.6294 |
| `messages_out_rate` | 0.9958 | 0.0373 | 0.5071 | 0.4094 |

![Copertura degli edge case](figures/edge_cases.png)

## 4. Consistenza

| metrica | Convoglio adattivo | Fusione di corsie | Incrocio senza semaforo | totale |
| --- | --- | --- | --- | --- |
| `best_option_rate` | 1 | 1 | 1 | 1 |
| `longitudinal_semantics_rate` | 1 | 0.9995 | 1 | 0.9998 |
| `risk_ttc_consistency_rate` | 1 | 1 | 1 | 1 |
| `decide_text_rate` | 1 | 1 | 1 | 1 |
| `outcome_agreement_rate` | 0.9957 | 0.999 | 0.9979 | 0.9984 |
| `longitudinal_outcome_agreement_rate` | 0.9957 | 0.9992 | 0.9979 | 0.9985 |
| `lane_change_outcome_agreement_rate` | 1 | 0.974 | n/d | 0.9745 |
| `sender_consistency_rate` | 1 | 1 | 1 | 1 |
| `protocol_reply_validity_rate` | 1 | 1 | n/d | 1 |
| `n_replies` | 29 | 212 | 0 | 241 |
| `collision_free_rate` | 1 | 1 | 1 | 1 |
| `episodes_with_agent_collisions` | 0 | 0 | 0 | 0 |
| `teleports` | 0 | 0 | 2 | 2 |

L'accordo decisione-esito confronta la manovra decisa con quanto osservato dopo l'orizzonte (0.5 s): `accelerate` deve aumentare la velocità, le manovre di rallentamento ridurla, `maintain_speed` mantenerla entro 1 m/s, un cambio di corsia deve avvenire. `follow` e `proceed` sono controlli continui e non vengono valutati.

![Accordo decisione-esito](figures/outcome_agreement.png)

## 5. Bilanciamento

| metrica | Convoglio adattivo | Fusione di corsie | Incrocio senza semaforo | totale |
| --- | --- | --- | --- | --- |
| `maneuver_entropy` | 0.3331 | 0.406 | 0.7349 | 0.6074 |
| `maneuver_imbalance_ratio` | 3,215 | 44,406 | 2,766 | 10,728 |

| split | campioni | episodi | entropia manovre | imbalance ratio | prompt duplicati |
| --- | --- | --- | --- | --- | --- |
| train | 66,628 | 233 | 0.8367 | 679.14 | 0 |
| val | 37,229 | 36 | 0.7072 | 3,108 | 0 |
| test | 32,663 | 31 | 0.7223 | 6,385 | 0 |

L'entropia è normalizzata sulle classi osservate (1 = perfettamente bilanciato); l'imbalance ratio è il rapporto tra la classe più e meno frequente.

![Distribuzione delle manovre](figures/maneuvers.png)

![Distribuzione del rischio](figures/risk.png)

## 6. Realismo

| metrica | Convoglio adattivo | Fusione di corsie | Incrocio senza semaforo | totale |
| --- | --- | --- | --- | --- |
| `speed_within_limit_rate` | 1 | 0.9975 | 0.9968 | 0.9978 |
| `accel_plausible_rate` | 1 | 1 | 1 | 1 |
| `implied_accel_plausible_rate` | 1 | 1 | 1 | 1 |
| `negative_lane_gaps` | 0 | 0 | 0 | 0 |
| `unsafe_headway_rate` | 0.0007 | 0.0008 | 0.0004 | 0.0007 |
| `critical_ttc_rate` | 0 | 0 | 0.0294 | 0.0108 |

| scenario | headway p5 / p50 / p95 (s) | TTC minimo p5 / p50 (s) | KPI di scenario (media) |
| --- | --- | --- | --- |
| Convoglio adattivo | 0.658 / 0.682 / 1.395 | 13.67 / 59.855 | decel_amplification=1.032, gap_error_rms_m=4.255, join_failed=0.01, joined_at_s=6, leader_min_accel=-4.169, min_intra_platoon_gap_m=14.299, platoon_size=4.51, tail_min_accel=-4.5 |
| Fusione di corsie | 0.885 / 1.529 / 2.656 | 13.65 / 31.7 | forced_stops_on_accel_lane=0.25, mainline_mean_speed_ms=26.815, mean_merge_position_m=25.316, mean_speed_ms=25.907, merge_completion_rate=1, merge_success_rate=1, merges_completed=11.43, merges_failed=0, merges_pending=0, ramp_vehicles=11.43, stopped_vehicle_time_s=1.562, time_loss_s=79.464 |
| Incrocio senza semaforo | 1.324 / 2.491 / 4.695 | 1.31 / 5.53 | agents_teleported=0.02, agents_unfinished=3.25, emergency_delay_s=5.313, mean_agent_delay_s=8.964, mean_delay_s=8.621, near_misses=2.54, throughput=23.49, time_loss_s=435.811 |

![Distribuzione del time headway](figures/headway.png)

## 7. Diversità

| metrica | Convoglio adattivo | Fusione di corsie | Incrocio senza semaforo | totale |
| --- | --- | --- | --- | --- |
| `rationale_templates` | 20 | 26 | 26 | 53 |
| `reasoning_templates` | 216 | 1,435 | 31,120 | 32,771 |
| `reasoning_template_ratio` | 0.0019 | 0.0061 | 0.1537 | 0.0594 |
| `edge_case_combinations` | 23 | 15 | 23 | 61 |

Sul train (cot, campione di 20,000 risposte): distinct-1 0.0042, distinct-2 0.0178, 8,006 template di risposta distinti (numeri e identificativi mascherati).

## 8. Formato e separazione degli split

| metrica | valore |
| --- | --- |
| episodi condivisi tra split | 0 |
| prompt del test presenti nel train | 0 |
| risposte riconvertibili nella decisione | 1 |
| token stimati per campione p50 / p95 / max | 979.75 / 1,835 / 2,905 |
