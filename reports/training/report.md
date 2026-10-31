# Report di training: fine-tuning e auto-miglioramento

> Generato da `scripts/self_improve.py` (stage DVC `self_improve`). Benchmark: episodi fissi in closed loop mai usati per l'addestramento + campione fisso del test split (open loop).

Modello in uso (*incumbent*): **round 2** — `/home/ml/tesi/runs/self_improve/round_02/adapter`.

## Round

| Round | Score | Accordo (manovra) | Accordo completo | Valide | Interventi shield | Collisioni agenti | Accuratezza open loop | Campioni di training | Esito |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 62.5% | 67.7% | 62.6% | 100.0% | 0.3% | 2 | 82.3% | — | promosso: fine-tuned on the Phase 2 dataset |
| 1 | 58.3% | 66.6% | 58.6% | 100.0% | 0.5% | 1 | 77.7% | 12251 | respinto: score 0.5826 does not improve on 0.6249 |
| 2 | 64.2% | 72.7% | 64.6% | 100.0% | 0.6% | 1 | 78.3% | 15769 | promosso: score 0.6249 -> 0.6418, agent collisions 2 -> 1 |
| 3 | 62.3% | 76.2% | 62.6% | 99.7% | 0.3% | 0 | 83.7% | 20527 | respinto: score 0.6234 does not improve on 0.6418 |

![Round](figures/rounds.png)

## Per scenario (incumbent)

| Scenario | Decisioni | Score | Accordo | Accordo messaggi | Interventi (invalid / safety) | Collisioni agenti |
| --- | --- | --- | --- | --- | --- | --- |
| Convoglio adattivo | 4680 | 85.0% | 85.0% | 96.0% | 0.0% / 0.0% | 0 |
| Fusione di corsie | 16141 | 61.8% | 61.9% | 91.9% | 0.0% / 0.3% | 0 |
| Incrocio senza semaforo | 7223 | 45.8% | 47.0% | 72.5% | 0.0% / 1.6% | 1 |

![Scenari](figures/scenarios.png)

## KPI di scenario: modello vs policy esperte

Stessi episodi del benchmark guidati dalle policy esperte (riferimento).

| Scenario | KPI | Modello | Esperto | Meglio se |
| --- | --- | --- | --- | --- |
| Fusione di corsie | `merge_success_rate` | 0.8333 | 1.0 | più alto |
| Fusione di corsie | `forced_stops_on_accel_lane` | 4.0 | 3.0 | più basso |
| Incrocio senza semaforo | `mean_agent_delay_s` | 7.185 | 11.72 | più basso |
| Incrocio senza semaforo | `near_misses` | 2.6667 | 3.0 | più basso |
| Convoglio adattivo | `gap_error_rms_m` | 6.2688 | 3.845 | più basso |
| Convoglio adattivo | `min_intra_platoon_gap_m` | 14.8 | 14.79 | più alto |

Policy esperte sul benchmark: 16719 decisioni, 0 collisioni tra agenti, 1 teleport.

## Open loop: manovra di riferimento → manovra del modello (incumbent)

| Riferimento | Corrette | Errori più frequenti |
| --- | --- | --- |
| `accelerate` | 61/80 | `maintain_speed` (11), `stop` (6), `decelerate` (2) |
| `change_lane_left` | 2/2 | — |
| `change_lane_right` | 0/1 | `decelerate` (1) |
| `decelerate` | 59/81 | `accelerate` (11), `maintain_speed` (9), `yield` (1) |
| `follow` | 98/98 | — |
| `maintain_speed` | 123/183 | `decelerate` (23), `accelerate` (16), `yield` (14) |
| `open_gap` | 5/6 | `follow` (1) |
| `proceed` | 27/32 | `yield` (4), `stop` (1) |
| `stop` | 72/90 | `accelerate` (14), `decelerate` (4) |
| `yield` | 23/27 | `proceed` (3), `stop` (1) |
