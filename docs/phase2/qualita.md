# Fase 2 — Qualità del dataset

> Obiettivo O4 della proposta: definire e applicare metriche di qualità (completezza, consistenza,
> bilanciamento delle classi, realismo) e una pipeline di validazione e versionamento (DVC, schema validation).
> Codice: `src/dataset/quality.py`, soglie: `configs/quality.yaml`, risultati: [report](../../reports/quality/report.md).

La validazione (`scripts/validate_dataset.py`, stage DVC `validate`) calcola le metriche per scenario e
complessive, le confronta con le soglie (*quality gate*) e termina con errore se un controllo fallisce. Così
`dvc repro` non produce una nuova versione del dataset che non rispetti i requisiti. Le tracce grezze vengono
lette un episodio alla volta, in streaming, per tenere sotto controllo la memoria con centinaia di migliaia di
record.

## 1. Completezza

| Metrica | Definizione | Soglia |
| --- | --- | --- |
| `schema_valid_rate` | righe valide secondo lo schema Pydantic (equivalente al JSON Schema in `docs/schema/`) / righe totali | 1 |
| `metadata_consistency_rate` | episodi in cui `metadata.n_decisions` coincide con le righe di `traces.jsonl` | 1 |
| `outcome_coverage` | record con esito risolto | 1 |
| `reasoning_core_steps_rate` | record il cui ragionamento contiene almeno `observe`, `assess_risk`, `consider_options`, `decide` | 1 |
| `maneuver_coverage` | manovre attese per lo scenario (`expected_maneuvers`) effettivamente presenti | 1 per scenario |
| `edge_case_coverage_min` | numero minimo di episodi in cui è attivo ciascun edge case dello scenario | ≥ 8 per scenario |
| `communication_rate`, `messages_out_rate` | record con messaggi V2V ricevuti / inviati | informativo |

## 2. Consistenza

Interna (il record è coerente con sé stesso) ed esterna (il record è coerente con la simulazione e con gli
altri agenti).

| Metrica | Definizione | Soglia |
| --- | --- | --- |
| `best_option_rate` | la decisione è l'opzione fattibile di utilità massima (ricontrollata indipendentemente dallo schema) | 1 |
| `longitudinal_semantics_rate` | `decelerate`/`open_gap`/`emergency_brake` non hanno target sopra la velocità attuale, `accelerate` non sotto (tolleranza 0.5 m/s) | ≥ 0.999 |
| `risk_ttc_consistency_rate` | il livello di rischio non è inferiore a quello implicato dal TTC minimo | 1 |
| `decide_text_rate` | il passo `decide` del testo nomina la manovra decisa | 1 |
| `longitudinal_outcome_agreement_rate` | **accordo decisione-esito**: dopo l'orizzonte (0.5 s) `accelerate` ha aumentato la velocità (o raggiunto il target), le manovre di rallentamento l'hanno ridotta, `maintain_speed` l'ha mantenuta entro 1 m/s | ≥ 0.97 per scenario |
| `lane_change_outcome_agreement_rate` | cambi di corsia decisi ed effettivamente avvenuti | ≥ 0.7 |
| `sender_consistency_rate` | i messaggi inviati hanno come mittente l'agente che decide | 1 |
| `protocol_reply_validity_rate` | ogni `accept`/`reject` risponde a una `request` realmente inviata nell'episodio ed è indirizzato al suo mittente | 1 |
| `collision_free_rate`, `episodes_with_agent_collisions` | nessuna collisione che coinvolga un agente | 1, 0 |

La soglia per i cambi di corsia è più bassa perché SUMO esegue il cambio solo se è sicuro anche per il
follower sulla corsia di destinazione, che può essere un veicolo legacy con un tempo di reazione maggiore:
l'agente allora riprova alla decisione successiva, e l'esito registrato (`lane_changed = false`) lo documenta.

## 3. Bilanciamento

| Metrica | Definizione | Soglia |
| --- | --- | --- |
| `maneuver_entropy` | entropia di Shannon della distribuzione delle manovre normalizzata su log K (K classi osservate): 1 = perfettamente bilanciato | train ≥ 0.6 complessiva, ≥ 0.5 per scenario |
| `maneuver_imbalance_ratio` | frequenza della classe più comune / meno comune | informativo |
| distribuzioni di rischio, ruoli, stili, tipi di episodio | conteggi | informativo |

Il bilanciamento è misurato sulle tracce grezze (distribuzione naturale) e sul train curato, per verificare
l'effetto della curation (figura `maneuvers.png` del report).

## 4. Realismo

| Metrica | Definizione | Soglia |
| --- | --- | --- |
| `speed_within_limit_rate` | velocità ≤ 1.1 × limite | ≥ 0.99 |
| `accel_plausible_rate`, `implied_accel_plausible_rate` | accelerazione misurata e implicata dall'esito ((v_{t+h} − v_t)/h) in [−9.5, 3] m/s² | ≥ 0.999 |
| `negative_lane_gaps` | gap negativi con leader/follower sulla stessa corsia oltre il rumore del sensore (1 m) | 0 |
| `unsafe_headway_rate` | decisioni con time headway dal leader < 0.5 s (velocità > 5 m/s) | ≤ 0.02 |
| percentili di headway e TTC, `critical_ttc_rate` | distribuzioni confrontabili con i valori tipici del traffico reale (headway mediano 1-2 s in autostrada) | informativo |
| KPI di scenario | tasso di immissioni riuscite, ritardo medio all'incrocio, errore di gap del plotone (medie sugli episodi) | informativo |

## 5. Diversità

| Metrica | Definizione |
| --- | --- |
| `rationale_templates`, `reasoning_templates` | pattern distinti di motivazione e di ragionamento completo con numeri e identificativi mascherati |
| `edge_case_combinations` | combinazioni distinte di edge case negli episodi |
| `distinct_1`, `distinct_2` | unigrammi/bigrammi distinti / totali nelle risposte del train (campione di 20 000) |
| `duplicate_prompt_rate` | prompt duplicati nel train (soglia ≤ 0.001) |

## 6. Formato e separazione degli split

| Metrica | Definizione | Soglia |
| --- | --- | --- |
| `leakage_episodes` | episodi presenti in più di uno split | 0 |
| `train_test_prompt_overlap` | prompt del test presenti identici nel train | 0 |
| `answer_parse_rate` | risposte riconvertibili con `parse_answer` nella decisione registrata, per entrambi i formati | 1 |
| `sample_tokens_estimate.p95` | lunghezza stimata dei campioni (≈ 4 caratteri per token) | ≤ 2048 |

## 7. Versionamento

- **Schema**: `SCHEMA_VERSION` in `src/agents/schema.py`, JSON Schema esportato in `docs/schema/`
  (`scripts/export_schema.py`); ogni record e ogni metadato riportano la versione.
- **Dati**: DVC (`dvc.yaml`, `dvc.lock`, cache locale in `.dvc/cache` con hardlink). Per condividere i
  dati serve un *remote* (`dvc remote add -d storage <percorso o URL>` e `dvc push`): non è ancora configurato.
- **Configurazione**: `configs/dataset.yaml` e `configs/quality.yaml` sono parametri DVC, quindi
  `dvc params diff` mostra cosa è cambiato tra due versioni.
