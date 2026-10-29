# Fase 1 — Modello agentivo del veicolo

> Obiettivo O2 della proposta: formalizzare il comportamento di un veicolo come agente secondo lo schema
> **percezione → ragionamento → azione** (PRA). Codice: `src/agents/`.

## 1. Definizione formale

Uno sciame è un insieme di agenti $\mathcal{A} = \{a_1, \dots, a_n\}$ immersi in un ambiente $E$ (la rete stradale
simulata in SUMO, con veicoli connessi e non connessi). Ogni agente è la tupla

$$a_i = \langle \text{id}_i,\ \rho_i,\ \pi_i,\ B_i,\ \Sigma_i,\ \delta_i,\ \alpha_i \rangle$$

| Simbolo | Significato | Implementazione |
| --- | --- | --- |
| $\rho_i$ | ruolo nello scenario (può cambiare nel tempo) | `Role` |
| $\pi_i$ | profilo comportamentale (stile, headway, cooperatività) | `AgentProfile` |
| $B_i$ | stato di credenza (memoria) | `AgentMemory` |
| $\Sigma_i$ | funzione di percezione (sensori + V2V) | `SensorModel`, `V2VChannel` |
| $\delta_i$ | funzione di deliberazione | `VehicleAgent.reason()` |
| $\alpha_i$ | funzione di attuazione | `VehicleAgent.act()` + `SumoEnv.apply()` |

A ogni istante di decisione $t_k = k \cdot \Delta t$ (default $\Delta t = 0.5$ s) l'agente esegue un'iterazione PRA:

$$P_t = \Sigma_i(E_t, M_t) \qquad B_t = \text{update}(B_{t-1}, P_t) \qquad R_t = \delta_i(P_t, B_t, \pi_i) \qquad A_t = \alpha_i(R_t)$$

dove $M_t$ sono i messaggi V2V ricevuti dall'ultima decisione. Il record del dataset è la tupla
$\langle P_t, B_t, R_t, A_t, O_{t+h} \rangle$ (`DecisionStep`), dove $O_{t+h}$ è l'esito osservato dopo l'orizzonte $h$
(velocità, cambio corsia, collisione, uscita dalla simulazione). $h = \Delta t = 0.5$ s, così l'esito dipende
solo dall'azione registrata e non anche dalla decisione successiva.

## 2. Percezione $P_t$

| Componente | Contenuto | Sorgente |
| --- | --- | --- |
| `ego` | posizione, velocità, accelerazione, heading, edge/corsia, posizione nella corsia | odometria (esatta) |
| `neighbors` | veicoli entro il raggio di sensing (max 8), con relazione (`lead`, `follow`, `left_lead`, …, `other`), gap (negativo su una corsia adiacente = veicolo affiancato), velocità di avvicinamento, TTC | sensori, con rumore gaussiano e *dropout* (occlusioni) |
| `road` | numero corsie, limite, distanza fine corsia / incrocio, percorso residuo, dati di scenario (`extras`) | mappa |
| `inbox` | messaggi V2V ricevuti | canale V2V con raggio, perdita di pacchetti e latenza |

Il TTC è calcolato solo per le relazioni sulla stessa corsia (`lead`/`follow`) e per il traffico trasversale
(heading non parallelo); per i veicoli su corsie adiacenti non è significativo e viene omesso.

## 3. Comunicazione V2V

I messaggi seguono un modello ispirato agli atti comunicativi FIPA-ACL: `performative` × `topic`.

| Performative | Uso |
| --- | --- |
| `inform` | stato del veicolo/plotone, claim rilasciato, cut-in segnalato |
| `request` | richiesta di gap (unicast), claim di attraversamento (broadcast), richiesta di join (unicast) |
| `accept` / `reject` | risposta a una `request` (campo obbligatorio `in_reply_to`) |
| `warn` | pericolo (frenata d'emergenza, veicolo lento) |

Topic: `state`, `merge_gap`, `crossing`, `platoon`, `platoon_join`, `cut_in`, `hazard`.
Il canale (`src/simulation/v2v.py`) modella raggio di copertura, perdita di pacchetti indipendente per destinatario
e latenza in passi di simulazione.

## 4. Stato di credenza $B_t$

`AgentMemory` conserva, con ritenzione di 10 s: l'ultimo messaggio per (mittente, topic), le richieste ricevute
ancora da evadere, le risposte alle proprie richieste, le richieste inviate e i *fatti* interni (impegni presi,
tempo di attesa, membri del plotone, …). Le informazioni V2V vengono considerate "fresche" solo entro un TTL
specifico (es. 1.5 s per i claim di attraversamento, 1 s per lo stato del predecessore nel plotone).

Dalla versione 1.1.0 dello schema ogni record contiene anche un'istantanea di $B_t$ presa **prima** del
ragionamento (`BeliefState`): i fatti della policy resi espliciti (`waiting_s`, `committed`, `yielding_to` con i
secondi residui, `members`, `desired_speed`, …), le proprie richieste con le risposte ricevute, i propri messaggi
della decisione precedente e i messaggi ancora freschi ricevuti prima dell'inbox corrente. Serve perché le
decisioni della policy dipendono anche da questo stato: senza, chi impara dalle tracce vede lo stesso prompt con
decisioni diverse (ad esempio "aspetto da 9 s: ho la precedenza" contro "sono appena arrivato"). Il difetto è
emerso nella Fase 3 dalla valutazione in closed loop (vedi [fine_tuning.md](../phase3/fine_tuning.md)).

## 5. Ragionamento $R_t$

Il ragionamento è **strutturato** e **auto-consistente per costruzione**:

1. una sequenza di passi tipizzati (`observe`, `assess_risk`, `recall`, `infer_intent`, `communicate`,
   `consider_options`, `decide`) con testo in linguaggio naturale → materiale Chain-of-Thought per la Fase 2;
2. una valutazione del rischio (`none` … `critical`, TTC minimo, gap minimo, fattori);
3. un insieme di opzioni, ognuna con manovra, velocità target, fattibilità e utilità;
4. la decisione = l'opzione **fattibile con utilità massima**, con una confidenza derivata dal margine di utilità
   rispetto alla seconda opzione.

Il punto 4 è verificato dallo schema (`Reasoning._decision_is_best_feasible_option`), così come la coerenza
tra decisione e azione (`DecisionStep._action_implements_decision`) e tra manovra e cambio corsia
(`Action._lane_change_matches_maneuver`). La suite di integrazione verifica inoltre la coerenza semantica
longitudinale (`decelerate`/`open_gap` non hanno mai target superiore alla velocità attuale, `accelerate` mai
inferiore).

## 6. Azione $A_t$

Spazio d'azione discreto ad alto livello (`Maneuver`) + parametri continui:

| Manovra | Significato | Attuazione TraCI |
| --- | --- | --- |
| `maintain_speed`, `accelerate`, `decelerate` | controllo longitudinale | `setSpeed(target)` |
| `emergency_brake` | frenata con decelerazione d'emergenza | `setDecel(emergencyDecel)` + `setSpeed(0)` |
| `stop`, `yield`, `proceed` | gestione dei punti di conflitto | `setSpeed(target)` |
| `change_lane_left/right` | cambio corsia (`lane_change` = ±1) | `changeLane(idx ± 1)` |
| `open_gap` | rallentare per far inserire un altro veicolo | `setSpeed(target)` |
| `follow` | controllo del gap (CACC/ACC) nel plotone | `setSpeed(v + a·1s)` |

Oltre alla manovra, l'azione contiene i messaggi V2V da inviare. Il modello di guida di SUMO resta attivo come
**livello di sicurezza di basso livello** (velocità sicura rispetto al leader, limiti di accelerazione): l'agente
decide *cosa* fare, SUMO garantisce la fisica. Gli agenti non effettuano cambi di corsia autonomi
(`laneChangeMode 512`): ogni cambio corsia nasce da una decisione registrata nel dataset.

Perché lo strato di sicurezza non contraddica le decisioni (e quindi le etichette del dataset):

- gli agenti hanno `speedFactor` fisso a 1.1: SUMO limita anche `setSpeed` a limite × speedFactor, e con il
  fattore casuale di default un `accelerate` poteva restare senza effetto;
- il tipo di veicolo degli agenti ha `sigma = 0` (nessuna guida imperfetta) e, nella fusione, `tau = 0.5` s,
  non più restrittivo dell'headway dei profili (0.72–1.76 s): altrimenti SUMO rifiutava cambi di corsia che la
  policy considerava sicuri;
- le manovre non critiche (`accelerate`, `decelerate`, `maintain_speed`, `open_gap`, cambi corsia) raggiungono
  la velocità target con al massimo la decelerazione di comfort del profilo per intervallo di decisione;
  `stop`, `yield`, `proceed`, `follow` ed `emergency_brake` sono applicate subito.

Il controllo "accordo decisione-esito" della Fase 2 ([qualita.md](../phase2/qualita.md)) misura questa proprietà.

## 7. Diagrammi UML

### 7.1 Classi (modello dati e agenti)

```mermaid
classDiagram
    direction LR
    class VehicleAgent {
        <<abstract>>
        +descriptor: AgentDescriptor
        +memory: AgentMemory
        +step(Perception) (Reasoning, Action)
        +perceive(Perception)
        +reason(Perception)* Reasoning
        +act(Perception, Reasoning) Action
        +send(performative, topic, content, receiver, in_reply_to)
    }
    class MergeAgent
    class IntersectionAgent
    class ConvoyAgent
    VehicleAgent <|-- MergeAgent
    VehicleAgent <|-- IntersectionAgent
    VehicleAgent <|-- ConvoyAgent
    VehicleAgent o-- AgentMemory
    VehicleAgent --> ReasoningBuilder : usa

    class DecisionStep {
        episode_id, scenario, step, time
    }
    DecisionStep *-- AgentDescriptor
    DecisionStep *-- Perception
    DecisionStep *-- Reasoning
    DecisionStep *-- Action
    DecisionStep *-- StepOutcome
    AgentDescriptor *-- AgentProfile
    Perception *-- VehicleState : ego
    Perception *-- "0..8" NeighborObservation
    Perception *-- RoadContext
    Perception *-- "*" V2VMessage : inbox
    Reasoning *-- "1..*" ReasoningStep
    Reasoning *-- RiskAssessment
    Reasoning *-- "1..*" Option
    Action *-- "*" V2VMessage : messages
```

### 7.2 Componenti della pipeline di simulazione

```mermaid
flowchart LR
    CFG[configs/scenarios/*.yaml] --> SC[Scenario<br/>lane_merge / intersection / convoy]
    SC -- build --> NET[netconvert<br/>.net/.rou/.sumocfg]
    NET --> SUMO[(SUMO via TraCI<br/>SumoEnv)]
    RUN[EpisodeRunner] --> SUMO
    RUN --> SEN[SensorModel]
    RUN --> V2V[V2VChannel]
    RUN --> AG[VehicleAgent x N]
    SC -- create_agent / road_context / eventi --> RUN
    RUN --> OUT[traces.jsonl + metadata.json<br/>data/raw/&lt;scenario&gt;/&lt;episodio&gt;]
```

### 7.3 Sequenza di un passo di decisione

```mermaid
sequenceDiagram
    participant R as EpisodeRunner
    participant S as SUMO (TraCI)
    participant Sc as Scenario
    participant Se as SensorModel
    participant C as V2VChannel
    participant A as VehicleAgent
    R->>S: simulationStep()
    R->>Sc: on_step(ctx) (eventi edge case)
    R->>C: deliver(step, posizioni)
    C-->>R: inbox per agente
    loop ogni agente (ogni Δt = 0.5 s)
        R->>Sc: road_context(veicolo)
        R->>Se: perceive(env, veicolo, road, inbox)
        Se-->>R: Perception
        R->>A: step(Perception)
        A->>A: perceive → reason → act
        A-->>R: Reasoning, Action
        R->>S: apply(Action) (setSpeed / changeLane)
        R->>C: send(messaggi)
        R->>R: registra DecisionStep
    end
    R->>R: risolve gli esiti a t + h
```

### 7.4 Casi d'uso

```mermaid
flowchart LR
    U((Ricercatore)) --> UC1[Configurare uno scenario]
    U --> UC2[Generare episodi / tracce]
    U --> UC3[Forzare edge case]
    U --> UC4[Ispezionare in sumo-gui]
    U --> UC5[Esportare lo JSON Schema]
    UC2 --> UC6[Validare le tracce<br/>schema + test di coerenza]
```

## 8. Scelte progettuali e limiti

- **Policy esperte a regole** come generatore simbolico: garantiscono tracce corrette, riproducibili e
  spiegabili; la diversità deriva da profili, parametri campionati, edge case e rumore. Nella Fase 2 si potrà
  affiancare un LLM per la parafrasi/diversificazione del testo del ragionamento.
- **Modello dei conflitti all'incrocio**: le traiettorie sono approssimate come corde tra corsia d'ingresso e
  d'uscita su un cerchio attorno all'incrocio (8 punti, guida a destra). Due movimenti confliggono se le corde
  si intersecano o condividono l'uscita.
- Il testo del ragionamento è in inglese, la lingua più adatta al fine-tuning degli SLM candidati.
- Determinismo: ogni sorgente di casualità deriva dal seed dell'episodio (RNG per veicolo indipendente
  dall'ordine di comparsa); `test_same_seed_reproduces_the_episode` lo verifica.
