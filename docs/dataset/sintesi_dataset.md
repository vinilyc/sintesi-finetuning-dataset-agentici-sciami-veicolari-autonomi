# Sintesi del dataset

> Obiettivo O3 della proposta: generare tracce decisionali sintetiche in formato instruction-following e
> Chain-of-Thought, garantendo diversità degli scenari e copertura dei casi limite.
> Codice: `src/dataset/`, script: `scripts/{generate,build,validate}_dataset.py`, pipeline: `dvc.yaml`.

## 1. Pipeline

```mermaid
flowchart LR
    CFG[configs/dataset.yaml<br/>piano + curation] --> GEN
    SC[configs/scenarios/*.yaml] --> GEN
    GEN[generate<br/>N istanze SUMO in parallelo] --> RAW[(data/raw<br/>traces.jsonl + metadata.json<br/>per episodio, manifest.json)]
    RAW --> BUILD[build<br/>validazione schema, riduzione ridondanza,<br/>split per episodio, bilanciamento, formati]
    BUILD --> PROC[(data/processed<br/>instruct/ cot/ train,val,test.jsonl)]
    BUILD --> SPL[(data/splits/episodes.json)]
    RAW --> VAL[validate<br/>metriche + quality gate]
    PROC --> VAL
    QCFG[configs/quality.yaml] --> VAL
    VAL --> REP[reports/quality<br/>report.md, metrics.json, figure]
```

Le tre fasi sono stage DVC: `dvc repro` esegue solo quelle i cui input (codice, configurazioni, dati) sono
cambiati, e `dvc.lock` registra l'hash di ogni input e output. Il dataset è quindi **riproducibile**
(stesso codice + stessa configurazione → stessi file, grazie ai seed) e **versionato**: ogni commit git con il
suo `dvc.lock` identifica esattamente una versione dei dati.

```powershell
.venv\Scripts\activate
dvc repro                 # intera pipeline (circa 10-15 minuti con 5 worker)
dvc repro validate        # solo ciò che serve per aggiornare il report
dvc metrics show          # metriche di qualità della versione corrente
dvc params diff           # differenze di configurazione rispetto all'ultimo commit
```

## 2. Piano di generazione

Per ogni scenario il piano (`src/dataset/generation.py`) è deterministico e garantisce la copertura dei casi
limite invece di affidarla al caso:

| Tipo di episodio | Numero (per scenario) | Edge case attivi |
| --- | --- | --- |
| `nominal` | 15 | nessuno: comportamento di base |
| `isolated` | 8 per ogni edge case | solo quell'edge case: effetto isolato |
| `random` | il resto (fino a 100) | campionati con le probabilità dello YAML: combinazioni |

I seed sono consecutivi da `seed_start` (1000, 2000, 3000) e ogni episodio è indipendente: la generazione
parallela (`ProcessPoolExecutor`, una istanza SUMO per worker) è riproducibile e **riprendibile**. Un episodio
già presente su disco con lo stesso piano (`generation.json`) non viene rigenerato.

Oltre agli edge case, la diversità deriva dai parametri campionati per episodio (flussi, lunghezze, quota di
veicoli connessi, profilo di velocità), dai profili degli agenti (stile, headway, cooperatività) e dal rumore
dei sensori e del canale V2V.

## 3. Curation

| Passo | Cosa fa | Perché |
| --- | --- | --- |
| Validazione | ogni riga viene validata con lo schema Pydantic; le righe non valide sono scartate e riportate | nessun record incoerente nel dataset |
| Riduzione della ridondanza | lungo la traiettoria di ogni agente, in una sequenza di decisioni con la stessa *firma* (ruolo, manovra, rischio, pattern della motivazione, tipi di messaggi ricevuti e inviati) si tiene un record ogni 6 (3 s); il primo di ogni sequenza e i record *salienti* (risposte accept/reject, warning, rischio alto o critico) sono sempre tenuti | ogni 0.5 s l'agente ripete spesso la stessa decisione: i duplicati quasi identici non insegnano nulla e sbilanciano il dataset |
| Split | per **episodio** (80/10/10), stratificato per (scenario, tipo di episodio, edge case forzato), ordine dato da un hash con seed, dimensioni col metodo dei resti maggiori | le decisioni consecutive dello stesso episodio sono quasi identiche: lo split per record le farebbe finire sia nel train che nel test |
| Bilanciamento | solo sul train: ogni classe (scenario, manovra, momento) è limitata a 3000 campioni; le classi più rare sono tenute tutte. Il *momento* (`src/dataset/moments.py`, dalla 1.8.0) è la prima regola rara che il ragionamento applica (per esempio cedere a un mezzo di soccorso, stallo risolto, claim mancante) oppure `routine` | `maintain_speed`/`follow` dominano le tracce grezze; val e test mantengono la distribuzione naturale |

## 4. Formati

Ogni campione è nel formato chat (`messages`) accettato direttamente dai chat template di Hugging Face/TRL,
più i metadati (`meta`: episodio, scenario, agente, ruolo, manovra, rischio, split, tipo di episodio, edge case e,
dalla 1.8.0, il momento della decisione, `meta.moment`).
I due formati condividono gli stessi record e lo stesso prompt; i file `instruct/*.jsonl` e `cot/*.jsonl`
sono allineati riga per riga.

**System prompt**: ruolo del modello (modulo decisionale di un veicolo connesso), spazio delle manovre,
performative V2V, formato della risposta.

**User prompt**: solo ciò che l'agente conosce al momento della decisione: contesto dello scenario,
identità e profilo, stato ego, strada, veicoli rilevati dai sensori, messaggi V2V ricevuti (con il loro id,
necessario per rispondere con `in_reply_to`) e, dalla versione 1.1.0, la memoria dell'agente (`Memory:`). Opzioni, utilità ed esiti non compaiono mai nel prompt.

Esempio reale (train, `cot`, episodio `lane_merge`, t = 71.5 s; il system prompt è omesso):

```text
Scenario: Highway on-ramp: ramp vehicles must merge from a finite acceleration lane into a two-lane highway, ...
Time: 71.5 s
Agent: ag_ramp_3, role merging, normal style, cooperative, desired time headway 1.18 s, standstill gap 2.06 m
Ego: speed 20.74 m/s, acceleration 0.00 m/s^2, lane 0 (3 lanes) on accel, heading 90 deg, position (407.3, 43.8)
Road: speed limit 27.78 m/s, distance to lane end 112.4 m, distance to junction n/a, in junction false, route ahead main_out
Context: on_acceleration_lane=true, segment=accel
Sensors:
- ag_ramp_2 [left_lead] gap 25.6 m, speed 26.17 m/s, closing -5.20 m/s
- ag_main_21 [left_follow] gap 47.4 m, speed 25.47 m/s, closing 4.82 m/s
- ag_main_20 [other] distance 30.8 m, speed 29.03 m/s, closing -8.25 m/s, heading 90 deg, lane accel_2
V2V inbox:
- [ag_main_21#1] ag_main_21 -> me: reject/merge_gap in reply to ag_ramp_3#2 {"reason": "not_cooperating"}
Memory:
- state: answered_requests=none, desired_speed=27.78, intent_sent=true, last_maneuver=maintain_speed, yielding_to=none
- my request [ag_ramp_3#2] to ag_main_21: merge_gap, sent 1.0 s ago, reject 0.5 s ago {"reason": "not_cooperating"}

Think step by step inside <reasoning>...</reasoning>, one line per step tagged with its kind (...), then give the
decision JSON inside <decision>...</decision>.
```

**Risposta `cot`**: i passi di ragionamento tipizzati, poi la decisione.

```text
<reasoning>
[observe] I am driving at 20.7 m/s (75 km/h) on the accel segment, lane 0 of 3; speed limit 27.8 m/s.
[assess_risk] Risk is none: no conflicting vehicle on a collision course.
[observe] I am on the acceleration lane, which ends in 112 m. In the target lane: leader ag_ramp_2 at 25.6 m moving 26.2 m/s; follower ag_main_21 at 47.4 m moving 25.5 m/s.
[recall] ag_main_21 rejected my merge request at t=71.0s ({'reason': 'not_cooperating'}).
[infer_intent] ag_main_21 will not yield: I must let it pass and merge behind it.
[consider_options] Options and utilities: change_lane_left (infeasible)=12.01, decelerate=6.5, maintain_speed=6, stop=1.
[decide] Decision: decelerate with target speed 20.2 m/s. Let ag_main_21 pass and merge behind it.
</reasoning>
<decision>{"maneuver": "decelerate", "target_speed": 20.24, "messages": []}</decision>
```

**Risposta `instruct`** (stesso record): solo la decisione, in JSON verificabile automaticamente.

```json
{"maneuver": "decelerate", "target_speed": 20.24, "messages": []}
```

`parse_answer` (`src/dataset/formats.py`) è l'inversa del formato: la stessa funzione servirà a valutare le
risposte del modello fine-tunato, confrontando manovra, velocità target e messaggi con il riferimento.

## 5. Versioni del dataset

La versione è in `configs/dataset.yaml`; ogni salto di versione nasce da un difetto trovato addestrando o
valutando un modello.

| Versione | Cambiamento | Perché |
| --- | --- | --- |
| 1.1.0 | memoria dell'agente nel prompt (`Memory:`, `BeliefState`) | lo stesso prompt portava a decisioni diverse ("aspetto da 9 s" contro "sono appena arrivato"): vedi [fine-tuning](../addestramento/fine_tuning.md#3-la-memoria-mancante-nei-prompt) |
| 1.2.0 | tolta dal prompt la manovra precedente | le etichette consecutive la ripetono quasi sempre: il modello imparava a copiarla e in closed loop restava fermo sulla corsia di accelerazione (*causal confusion*) |
| 1.3.0 | gap sicuro dei vicini di corsia nel prompt ("safe X m"), con la stessa `safe_gap()` delle policy | un modello da 0,5B sbagliava questo calcolo circa una volta su due |
| 1.4.0–1.6.0 | protocollo di immissione 2.0 e 3.0 (beacon, leader virtuale, cerniera, veicolo fermo troppo vicino) | stalli fra veicoli in immissione e mainline |
| 1.7.0 | il ragionamento mostra i conti sui valori percepiti, opzioni in ordine di priorità senza utilità, elenchi di al massimo 3 veicoli; domande di addestramento (`data/qa`) | il modello copiava etichette e priorità invece di calcolare ([phi3_v2.md](../addestramento/phi3_v2.md)) |
| 1.8.0 | stesse decisioni della 1.7.0; all'incrocio il ragionamento dice quali claim sono in conflitto con il mio percorso e perché (lati del percorso) e calcola la velocità per cedere il passo; il car following scrive `target = min(..., velocità desiderata)`; train bilanciato per (scenario, manovra, momento), con `meta.moment` | in closed loop il v3 dava la precedenza a veicoli non in conflitto e cedeva il passo senza rallentare; i momenti rari avevano poche decine di esempi nelle 12 000 decisioni ([report 1.8.0](../../reports/quality/dataset_1_8/README.md)) |
| 1.9.0 | stesse decisioni della 1.8.0; all'incrocio il ragionamento nomina i due bracci e il loro lato (`crosses: S on my left, W on my right`); nella fusione scrive i confronti della regola del leader virtuale anche quando non apre lo spazio (momento `lm_no_gap`) | nelle prove di regressione il v5 cedeva a veicoli non in conflitto chiamando "crosses" percorsi con i due estremi dallo stesso lato, e apriva lo spazio per veicoli della rampa che la regola ignora ([validazione 1.9.0](../../reports/quality/dataset_1_9/validation.md)) |

Composizione della versione 1.8.0, quella registrata in DVC. La simulazione è quella della 1.6.0; i conteggi dopo la riduzione
della ridondanza cambiano di poco perché la firma delle sequenze ripetute include il testo della motivazione:

| | Convoglio adattivo | Fusione di corsie | Incrocio senza semaforo | Totale |
| --- | --- | --- | --- | --- |
| episodi | 100 | 100 | 100 | 300 |
| decisioni grezze | 115 076 | 234 501 | 202 453 | 552 030 |
| dopo riduzione della ridondanza | 55 242 | 131 617 | 104 975 | 291 834 |
| campioni train / val / test | 8 265 / 7 164 / 5 813 | 12 857 / 16 169 / 11 901 | 45 506 / 13 896 / 14 949 | 66 628 / 37 229 / 32 663 |

Il train è bilanciato (al massimo 3000 campioni per scenario, manovra e momento): le situazioni comuni sono
ridotte, i momenti rari tenuti tutti. Dalla 1.8.0 è più grande di validazione e test (nella 1.7.0, bilanciato solo
per scenario e manovra, aveva 36 830 campioni); validazione e test mantengono la distribuzione naturale. Ogni
campione esiste in entrambi i formati.
I controlli di qualità e le figure sono nel [report di qualità](../../reports/quality/report.md).

## 6. Correzioni emerse dalla generazione su larga scala

Le metriche di consistenza hanno rivelato tre difetti dell'ambiente di simulazione che rendevano alcune etichette
smentite dall'esito osservato (solo il 23-60% degli `accelerate` aumentava davvero la velocità nella fusione):

1. il `speedFactor` casuale di SUMO limitava in silenzio le velocità comandate dagli agenti;
2. l'esito veniva osservato dopo 1 s, cioè dopo la decisione successiva (a 0.5 s), non solo dopo quella
   registrata;
3. le decisioni di car following trattavano come "strada libera" un leader più lento ma oltre la distanza di
   sicurezza, e i comandi di velocità venivano applicati con frenate fino a 4.5 m/s² (oscillazioni).

Dopo le correzioni (descritte in [modello_agentivo.md](../simulazione/modello_agentivo.md) §6) l'accordo
decisione-esito è sopra il 99% su tutte le manovre longitudinali; il controllo è ora un quality gate.

La prima generazione completa (300 episodi) è stata poi **bloccata dal quality gate** sulle collisioni: 4
episodi dell'incrocio su 100 contenevano una collisione tra agenti, mai emersa nei 30 episodi di validazione
dell'ambiente di simulazione. L'analisi delle tracce ha mostrato tre difetti del protocollo di attraversamento:

1. due agenti confrontavano dati di epoche diverse (il proprio stato attuale contro il claim dell'altro,
   vecchio di 0.5 s) e si davano entrambi la precedenza: ora il confronto avviene con il proprio claim inviato
   nello stesso istante, e tra due veicoli impegnati vince chi si è impegnato prima;
2. con perdita di pacchetti un agente poteva impegnarsi basandosi sul claim non aggiornato di un veicolo in
   conflitto: ora entro la distanza di arresto attende un claim fresco;
3. un veicolo che attraversava l'incrocio davanti all'agente veniva scambiato per il veicolo davanti in coda,
   e l'agente non si preparava a fermarsi alla linea.

Dopo le correzioni (con un test di regressione per ciascuna) i 100 episodi dell'incrocio non contengono
collisioni. È un esempio del ruolo della validazione: i controlli di qualità su larga scala trovano casi rari
che i test su pochi episodi non vedono.

## 7. Limiti

- Il testo del ragionamento nasce da template delle policy esperte: è corretto e coerente, ma la varietà
  lessicale è bassa (vedi la sezione Diversità del report). Una parafrasi controllata con un LLM, verificata
  con `parse_answer` e con i controlli di consistenza, è l'estensione naturale (generatore simbolico + LLM).
- I prompt contengono valori numerici a 2 decimali: un modello piccolo deve imparare a leggerli; una
  discretizzazione (per esempio "gap 21 m") è un'alternativa da valutare in fase di fine-tuning.
- La simulazione è solo SUMO (dinamica semplificata, nessun sensore realistico): il realismo è quello
  microscopico del traffico, non quello percettivo.
