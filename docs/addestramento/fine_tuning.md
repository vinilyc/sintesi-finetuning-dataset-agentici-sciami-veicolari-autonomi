# Fine-tuning e auto-miglioramento in closed loop

> Obiettivo O5 della proposta (fine-tuning di un modello piccolo sul dataset sintetico), esteso con un ciclo di
> auto-miglioramento in simulazione; obiettivo O6 (agente dimostrativo). Codice: `src/training/`, script:
> `scripts/{train_sft,self_improve,counterfactual,final_eval,run_learned}.py`, parametri: `configs/training.yaml`
> (sola fusione di corsie: `configs/training_lane_merge*.yaml`), stage DVC `train` e
> `self_improve`.

## 1. Architettura

```mermaid
flowchart LR
    DS[(data/processed<br/>instruct/train)] --> R0[round 0<br/>SFT LoRA]
    R0 --> INC{{modello in uso}}
    INC --> RO[rollout in SUMO<br/>il modello guida gli agenti]
    RO --> VER[verifica<br/>etichetta dell'esperto sugli stati visitati<br/>+ esito simulato]
    VER --> SEL[selezione<br/>errori, stati prima di collisioni,<br/>quota di stati corretti]
    SEL --> AGG[(aggregazione<br/>tutti i round + replay del dataset)]
    AGG --> FT[fine-tuning<br/>dal modello in uso]
    FT --> GATE{gate sul benchmark<br/>score o tempo perso migliori,<br/>collisioni ≤}
    GATE -- promosso --> INC
    GATE -- respinto --> INC
```

| Componente | File | Ruolo |
| --- | --- | --- |
| Configurazione | `src/training/config.py`, `configs/training.yaml` | modello base, LoRA, training, inferenza, benchmark, ciclo |
| Dati | `src/training/data.py` | esempi chat → formato prompt/completion di TRL |
| Fine-tuning | `src/training/sft.py` | LoRA con TRL; loss solo sulla risposta; esempi più lunghi del contesto scartati (non troncati) |
| Inferenza | `src/training/inference.py` | decoding greedy a batch con cache statica e CUDA graph |
| Controller | `src/training/controller.py` | il modello al posto delle policy nel runner, con fallback e shield |
| Rollout | `src/training/rollout.py` | episodi guidati dal modello o dagli esperti; curriculum degli edge case |
| Valutazione | `src/training/evaluation.py` | metriche closed loop e open loop; KPI per episodio e differenza appaiata fra due modelli sugli stessi semi |
| Controfattuali | `src/training/counterfactual.py` | rami alternativi degli stati di interazione e rietichettatura dove un'altra scelta è più fluida |
| Ciclo | `src/training/loop.py` | round, selezione, gate, stato riprendibile (`rounds.json`) |
| Valutazione finale | `src/training/final_eval.py` | più modelli ed esperti su un insieme ampio di semi nuovi, confronto episodio per episodio |
| Porte TraCI | `src/simulation/ports.py` | un insieme disgiunto di porte per ogni processo che avvia SUMO in parallelo |
| Report | `src/training/report.py` | `reports/training/report.md`, `metrics.json`, figure |

## 2. Scelte progettuali

**Modello e formato.** `Qwen2.5-0.5B-Instruct` con LoRA (r 16, tutte le proiezioni lineari) in bf16 su una RTX 3070
da 8 GB. Il formato è `instruct` (solo il JSON della decisione, ~70 token): in closed loop ogni agente decide ogni
0.5 s, e il formato `cot` (~300 token di ragionamento) sarebbe circa 4 volte più lento.

**Inferenza in closed loop.** Con `generate` di Transformers un modello piccolo è limitato dall'overhead di Python e
del lancio dei kernel (~60 ms per token, indipendentemente dal batch). `GraphDecoder` registra un passo di decoding
in un CUDA graph per ogni dimensione di batch (cache KV statica, maschera di attenzione additiva aggiornata sul
posto): ~16 ms per token per l'intero batch di agenti dello stesso istante. In float32 il risultato coincide con il
forward standard (test `test_static_decoder_equals_greedy_generate`).

**Il modello nel simulatore.** Il runner accetta un `DecisionController`: a ogni istante le policy esperte
ragionano comunque (le loro decisioni sono le etichette, come in DAgger), poi il controller esegue la risposta del
modello. Senza controller le tracce sono identiche byte per byte a quelle del dataset (verificato rigenerando il
dataset: stesso hash DVC). Le richieste V2V dell'esperto non eseguite vengono ritirate dalla sua memoria, così le
risposte degli altri veicoli si riferiscono ai messaggi realmente inviati (`retract`). Allo stesso modo `adopt`
riallinea all'azione eseguita lo stato che il ragionamento dell'esperto aveva modificato come se fosse stata
eseguita la sua: all'incrocio l'impegno ad attraversare, il rilascio dell'incrocio e le claim inviate; nella
fusione il beacon di immissione, le richieste a cui ha risposto e la promessa di lasciare spazio; nel convoglio
gli avvisi di cut-in, le richieste di ingresso a cui ha risposto e i membri del plotone (`VehicleAgent.adopt` e
`replies` in `src/agents/base.py`, chiamati da `execute` in `src/training/controller.py`). Senza, il prompt
successivo mostrava fatti dell'esperto mai avvenuti, per esempio `committed=True` mentre il modello si era
fermato.

**Interventi.** Se la risposta non è valida (JSON malformato, manovra inesistente, risposta a una richiesta mai
ricevuta) viene eseguita l'azione dell'esperto (`invalid`); con lo shield attivo, una risposta che non frena in una
situazione critica (frenata d'emergenza o rischio critico per l'esperto) è sostituita (`safety`). Gli interventi
sono contati: uno score alto non può nascondere un modello che si regge sullo shield.

**SUMO in parallelo.** Rollout, benchmark, generazione del dataset e rami controfattuali avviano molti SUMO
insieme. `traci.start` chiede al sistema una porta libera, chiude il socket di prova e solo dopo lancia SUMO, così
due processi possono ricevere la stessa porta. `src/simulation/ports.py` assegna a ogni processo del pool un
proprio slot e quindi un insieme di porte disgiunto da quello degli altri (le porte `p` con
`(p - 10000) mod 400 = slot`). Gli insiemi sono intercalati su tutto l'intervallo, quindi un blocco riservato dal
sistema (Windows ne riserva a blocchi di 100 per Hyper-V/WSL) costa a ogni processo al massimo una o due porte.
Una porta viene data solo se in quel momento si può aprire; se SUMO la perde comunque, il tentativo successivo usa
la porta seguente dello slot.

## 3. La memoria mancante nei prompt

Il primo round 0, addestrato sul dataset 1.0.0, aveva 100% di risposte valide ma solo il 75% di accuratezza sulla
manovra in open loop e il 54% di accordo con l'esperto in closed loop. Nella demo su sumo-gui (fusione, traffico
denso) dopo 40 s i veicoli in autostrada ripetevano `open_gap` e l'81% dei veicoli finiva fermo, contro il 3% con le
policy esperte sullo stesso episodio.

L'analisi degli errori ha mostrato che le decisioni dell'esperto dipendono da stato interno non presente nel
prompt: il tempo di attesa e l'impegno ad attraversare all'incrocio (regola anti-stallo), la promessa di cedere il
passo a un veicolo in rampa con la sua scadenza, il proprio claim precedente usato per il confronto di precedenza,
la velocità desiderata derivata dallo stile di guida. Lo stesso prompt corrispondeva quindi a decisioni diverse: un
limite informativo che nessun addestramento, nemmeno il ciclo DAgger, può superare.

La correzione è nel modello dei dati (schema 1.1.0, `BeliefState`): ogni record contiene la memoria dell'agente
presa prima del ragionamento, resa nel prompt come sezione `Memory:`. Il dataset è stato rigenerato (stessi
episodi e conteggi, 38/38 controlli superati) e il round 0 riaddestrato.

## 4. Metriche

| Metrica | Definizione |
| --- | --- |
| `valid_rate` | risposte del modello interpretabili e coerenti col protocollo |
| `maneuver_agreement` | stessa manovra dell'esperto sullo stato visitato dal modello |
| `agreement` | stessa manovra e velocità target entro 1 m/s |
| `message_agreement` | stessi messaggi V2V (performative, topic, destinatario) |
| `intervention_*_rate` | azioni dell'esperto eseguite al posto del modello (`invalid`, `safety`) |
| **`score`** | decisioni corrette **ed** eseguite dal modello, media degli scenari con peso uguale |
| `agent_collisions` | collisioni che coinvolgono un agente (vincolo del gate) |
| KPI di scenario | tasso di fusioni riuscite, fermate forzate in rampa, tempo perso per episodio (fusione e incrocio), ritardo all'incrocio, quasi-collisioni, errore di distanza nel plotone; confrontati con quelli delle policy esperte sugli stessi episodi (media, mediana e valore di ogni episodio) |
| open loop | accuratezza e accuratezza bilanciata della manovra, MAE della velocità target, matrice di confusione su un campione fisso del test split |

Il benchmark usa episodi fissi (seed 9100+, 9200+, 9300+), mai usati per l'addestramento: i rollout dei round
usano seed 5000+ (test `test_training_config_loads_and_benchmark_is_disjoint_from_rollouts`).

## 5. Il ciclo di auto-miglioramento

1. **Rollout**: il modello in uso guida gli agenti in episodi nuovi; gli edge case sono estratti con probabilità
   proporzionale al tasso di errore del modello in quell'edge case (curriculum), più una soglia minima.
2. **Verifica e selezione**: per ogni stato visitato si hanno l'etichetta dell'esperto e l'esito simulato. Si
   tengono gli stati in cui il modello ha sbagliato o ha richiesto un intervento, gli stati nei 3 s prima di una
   collisione (ripetuti 3 volte) e il 10% degli stati corretti.
3. **Aggregazione e fine-tuning**: dal modello in uso, sugli stati selezionati di tutti i round più 4000 esempi
   del dataset originale (contro l'oblio catastrofico).
4. **Gate**: il candidato sostituisce il modello in uso solo se lo score del benchmark migliora (o, con
   `criterion: time_loss`/`kpi`, un KPI dello scenario migliora in modo significativo) e né le collisioni tra
   agenti né i compiti non completati (ad esempio veicoli della rampa mai immessi) aumentano.

**Oltre l'esperto.** Il ciclo DAgger insegna al modello a imitare l'esperto: una volta raggiunto, il gate sullo
score lo spinge a tornare a imitarlo anche dove fa meglio (nei cicli sulla fusione di corsie il round 2 aveva un
accordo di 0.921 contro 0.862 del round 1, ma 15 s di tempo perso in più per episodio). Due estensioni:

- **Rietichettatura controfattuale** (`counterfactual`, `scripts/counterfactual.py`): per gli stati di interazione
  visitati nei rollout l'episodio viene ripreso da un checkpoint e diramato per ogni alternativa (opzioni
  dell'esperto, decisione del modello, varianti di velocità). Ogni alternativa viene eseguita per 1 s, poi tutti
  seguono l'esperto per 20 s. L'etichetta viene sostituita se un'alternativa riduce il tempo perso oltre un
  margine senza collisioni, teletrasporti, immissioni fallite o frenate più brusche.
- **Gate sul tempo perso** (`gate.criterion: time_loss`): il candidato deve perdere meno tempo del modello in uso,
  conservare un accordo con l'esperto di almeno `min_agreement` e non aumentare collisioni o compiti non
  completati. Il tempo perso varia molto fra un episodio e l'altro (19-274 s nella fusione di corsie), quindi i due
  modelli vengono confrontati episodio per episodio sugli stessi semi (`paired_difference`): la differenza media
  deve essere sotto zero di almeno `significance_z` errori standard (1.645: test unilaterale al 95%). Con una
  deviazione standard delle differenze di ~13 s, il benchmark di 12 episodi dava un errore standard di ~3.8 s;
  quello di 48 episodi (12 nominali + 36 con edge case) lo porta a ~1.9 s.

`configs/training_lane_merge_cf.yaml` riparte dal miglior modello del ciclo sulla fusione di corsie con la
rietichettatura controfattuale; `configs/training_lane_merge_v3.yaml` riaddestra il round 0 sul dataset 1.6.0
(protocollo 3.0 dell'esperto) e usa il gate sul tempo perso con il benchmark di 48 episodi.

**Convoglio e incrocio.** `configs/training_adaptive_convoy.yaml` e `configs/training_unsignalized_intersection.yaml`
applicano lo stesso metodo della v3 a un solo scenario per volta, con le scelte che seguono.

- *Round 0 riusato.* L'adapter `models/round_00` (dataset 1.6.0) è addestrato su tutti e tre gli scenari; le versioni
  1.4–1.6 hanno cambiato solo la fusione, quindi per convoglio e incrocio i dati sono attuali. I tre cicli partono
  dallo stesso modello (`loop.init_adapter`) e sono confrontabili; `sft.out` punta a una cartella nuova, così un
  riaddestramento accidentale non sovrascrive il round 0 condiviso. Il replay usa il train split di tutti gli scenari.
- *Gate su un KPI dello scenario* (`gate.criterion: kpi`, `gate.kpi`): stesso test appaiato unilaterale della v3
  (z 1.645), con la direzione del KPI presa da `evaluation.KPIS`. Il `time_loss` della fusione è il caso
  `kpi: time_loss_s`.
  - **Incrocio: `time_loss_s`**, calcolato con la stessa formula della fusione su tutti i veicoli presenti a ogni
    passo. Il ritardo medio (`mean_agent_delay_s`) conta solo gli agenti arrivati: un modello che blocca l'incrocio
    o fa aspettare i veicoli non connessi risulterebbe migliore (nel primo ciclo su tre scenari il modello aveva un
    ritardo più basso dell'esperto, 4.7 contro 11.7 s, ma più collisioni e quasi-collisioni). Il benchmark dura fino
    a 180 s e l'episodio finisce quando la rete si svuota: con i 120 s del dataset restavano in rete fino a 41
    veicoli anche con l'esperto.
  - **Convoglio: `gap_error_rms_m`.** La velocità del plotone è decisa dal profilo di missione del leader, quindi il
    tempo perso dice poco; il compito è mantenere la distanza CACC. Nel primo ciclo il modello aveva l'88% di
    accordo con l'esperto ma 39 m di errore contro 3.8: piccoli errori di velocità, ancora "in accordo", si sommano
    in un plotone allungato. La durata resta 120 s: il profilo di velocità e il traffico di fondo sono estratti
    sulla durata dell'episodio (un'altra durata darebbe episodi diversi).
- *Compiti non completati* (`evaluation.TASK_FAILURES`): incrocio, agenti mai arrivati o teletrasportati da SUMO
  fuori da un ingorgo; convoglio, richiesta di aggancio non completata.
- *Non inferiorità sui KPI di sicurezza secondari* (`gate.non_inferiority`): quasi-collisioni nell'incrocio, distanza
  minima nel plotone. Il candidato è respinto solo se il peggioramento appaiato supera la tolleranza di z errori
  standard: le quasi-collisioni sono rumorose (deviazione standard ~2 per episodio) e un vincolo "nessun aumento"
  respingerebbe per caso circa metà dei candidati equivalenti. Le collisioni, rare, restano a "nessun aumento".
- *Soglia di accordo fissata prima dei candidati* (`gate.min_agreement: round_0`): l'accordo del round 0 sul
  benchmark. Nella fusione 0.85 è stato scelto dopo aver visto il round 1 (0.862); qui la regola è decisa prima: il
  ciclo non può imitare l'esperto meno del modello di partenza.
- *Raccolta con l'incumbent* (`loop.rollout.collector: incumbent`). Nella v3 il round 3, addestrato dal round 1 sugli
  stati raccolti dal round 2 (respinto), ha lasciato veicoli mai immessi in 4 episodi del benchmark: un modello
  respinto che si blocca riempie il round successivo dei propri blocchi. La fusione resta con `latest`.
- *Esperti sul benchmark* (48 episodi, prima del ciclo). Convoglio: errore di distanza 3.79 ± 3.13 m, 1 aggancio
  non completato su 15 richieste, nessuna collisione. Il veicolo che chiede di agganciarsi andava in errore quando
  lo stato V2V più recente del leader era precedente all'accettazione (2 semi su 48): ora vale la lista dei membri
  dell'ACCEPT; i 29 episodi del dataset con aggancio si rigenerano identici byte per byte. Incrocio: tempo perso
  600 ± 637 s per episodio (23–2455: pochi episodi congestionati pesano molto), 4 episodi arrivano al limite di
  180 s e in uno (traffico intenso con perdita di pacchetti al 35%) 9 agenti sono ancora in coda: una debolezza
  dell'esperto in quella combinazione, non un blocco. Il gate è relativo, quindi non ne dipende.

Il ciclo è riprendibile (`runs/self_improve/rounds.json`) ed è lo stage DVC `self_improve` (output persistente).

## 6. Risultati

### Round 0

16 000 esempi `instruct` del train split, 1 epoca (1000 passi, batch effettivo 16), ~87 minuti sulla RTX 3070.

**Open loop** (600 esempi fissi del test split, `seed 0`):

| | dataset 1.0.0 (senza memoria) | dataset 1.1.0 (con memoria) |
| --- | --- | --- |
| loss finale di training | 0.116 | 0.090 |
| risposte valide | 1.000 | 1.000 |
| accuratezza della manovra | 0.753 | **0.822** |
| accuratezza bilanciata | 0.674 | **0.756** |
| accordo (manovra + velocità entro 1 m/s) | 0.700 | **0.775** |
| MAE velocità target (m/s) | 0.256 | **0.193** |
| accordo per scenario: plotone / fusione / incrocio | 0.946 / 0.714 / 0.707 | 0.892 / 0.803 / 0.717 |

Con la memoria i prompt degli incroci congestionati arrivano a ~3500 token (casella V2V e memoria di decine di
veicoli): la cache del decoder è di 4096 token (`inference.cache_len`); con 3072 il 6.7% degli esempi del test
split non entrava e veniva contato come risposta non valida.

**Closed loop**, demo della fusione (`lane_merge`, seed 9001, traffico denso e perdita di comunicazioni, 90 s,
stesso episodio per i tre controllori):

| | modello v1.0 | modello v1.1 | policy esperte |
| --- | --- | --- | --- |
| veicoli fermi (< 1 m/s) a 80–90 s | 81% | 28% | 3% |
| velocità media degli agenti (m/s) | 11.9 | 23.3 | 20.4 |
| veicoli arrivati a destinazione | 16 | 40 | 34 |
| fusioni completate (14 veicoli in rampa) | 4 | 12 | 11 |
| fermate forzate sulla corsia di accelerazione | 8 | 2 | 4 |
| collisioni tra agenti / teleport | 0 / 0 | 0 / 0 | 0 / 0 |
| decisioni eseguite dal modello | 1.000 | 0.998 | — |
| accordo con l'esperto | 0.34 | 0.62 | — |

Con la memoria l'ingorgo scompare. Restano due differenze dall'esperto, che sono il lavoro del ciclo: il modello
annuncia raramente l'intenzione di immettersi (4 messaggi V2V contro 96) e, a fine episodio, il rallentamento
torna a crescere.

### Ciclo di auto-miglioramento

*In corso: `reports/training/report.md` riporta lo score del benchmark e i KPI di ogni round.*

### Valutazione finale

Il benchmark del ciclo è piccolo perché viene eseguito a ogni round e serve solo a decidere le promozioni. I numeri
finali vengono da `scripts/final_eval.py`: esperti e modelli scelti guidano gli stessi episodi su semi mai usati
altrove (di default 25 nominali + 75 con edge case dal seme 20000). `final.md` riporta per ogni modello media e
mediana dei KPI e, per ogni coppia di modelli, la differenza appaiata con intervallo al 95% (t di Student), la mediana e in quanti
episodi ciascuno fa meglio. La valutazione è riprendibile: gli episodi già completati vengono tenuti.

## 7. Demo: SUMO-GUI e CARLA

`scripts/run_learned.py` fa guidare gli agenti al modello in uso (`--expert`: alle policy esperte) e stampa le
metriche dell'episodio; `--gui` lo mostra in sumo-gui, `--carla` in 3D in CARLA.

La co-simulazione (`src/simulation/cosim.py`, `src/simulation/carla_bridge.py`) lascia a SUMO tutta la
simulazione e usa CARLA solo come visualizzatore:

1. la rete SUMO dell'episodio è esportata in OpenDRIVE con `netconvert` e CARLA genera un mondo con le stesse
   strade (modalità OpenDRIVE standalone): gli scenari non dipendono dalle mappe di CARLA;
2. il bridge ufficiale di CARLA (`Co-Simulation/Sumo`) si collega a SUMO come secondo client TraCI
   (`--num-clients 2`, ordine 2) e crea/muove un attore CARLA per ogni veicolo SUMO, in modalità sincrona;
3. la telecamera segue un veicolo (il primo in rampa nella fusione, il leader nel plotone) o inquadra l'incrocio.

Il lato CARLA gira in un processo separato con un proprio interprete (`.venv-carla`, `carla.python` in
`configs/paths.yaml`): il client `carla` deve avere la versione del server (0.9.15), pubblicata solo fino a
Python 3.10, mentre il progetto usa Python 3.12 (il client 0.9.16 fallisce deserializzando il mondo). A fine
episodio il processo principale lascia SUMO e crea un file di stop: il bridge esce, rimette CARLA in modalità
asincrona e rimuove i suoi attori.

L'episodio co-simulato produce le stesse decisioni e metriche di quello senza CARLA (verificato sulla demo della
fusione: 3104 decisioni, stessi KPI).

### Replay di un episodio registrato

Con Phi-3 ogni decisione richiede alcuni secondi, quindi un episodio guidato dal modello in diretta in CARLA scorre
al rallentatore. `scripts/replay_episode.py` (`src/training/replay.py`) rigioca invece un episodio già registrato
(rollout del ciclo chiuso o demo), senza modello e senza GPU, alla velocità scelta (`--speed 1` tempo reale,
`0.5` rallentato, `0` il più veloce possibile), in sumo-gui (`--gui`) o in CARLA (`--carla`):

```
python scripts/replay_episode.py runs/phi3_closed_loop_lane_merge/phi3_cot_r0/rollouts/lane_merge/lane_merge_seed20000 --carla
```

1. lo scenario è ricostruito da `metadata.json` (configurazione, seed e variante; i casi limite registrati sono
   forzati, e poiché le estrazioni casuali avvengono comunque la variante risulta identica, controllata);
2. `ReplayController` (`src/training/controller.py`) riesegue a ogni decisione quello che fu eseguito, letto da
   `learner.jsonl`: la risposta del modello (stessi messaggi V2V, stessi id) oppure l'azione esperta quando la
   risposta non era valida o lo scudo era intervenuto. Un episodio degli esperti (senza `learner.jsonl`) è
   rigiocato dagli esperti stessi;
3. SUMO e le policy esperte sono deterministici, quindi l'episodio è lo stesso: a fine replay `compare` controlla
   che decisioni, percezioni, azioni, esiti e metriche coincidano riga per riga con la registrazione (il testo del
   ragionamento esperto è confrontato a parte, perché cambia con i template dei dataset 1.7.0 e 1.8.0). Se una decisione non
   corrisponde più (codice o SUMO cambiati) il replay si ferma con `ReplayDivergence`.

Verificato sugli episodi di Phi-3 r0 (fusione seed 20000: 752 decisioni, 33 min con il modello, 1,6 s in replay;
incrocio seed 20000-20004, incluse le due collisioni) e degli esperti: tutti identici con il codice di allora.
Un episodio guidato dal modello si riproduce identico solo con il codice con cui è stato registrato. Gli episodi
registrati prima che `execute` chiamasse `adopt` (r0, e il seed 20000 del v3) con il codice attuale non
coincidono più (`compare` riporta `identical: false`): cambia lo stato dell'esperto, e con esso le etichette e le
azioni eseguite quando la risposta non era valida. Gli episodi degli esperti non passano da `execute`.
L'uscita va in `runs/replay`
(`--out`), mai sopra la registrazione.

## 8. Limiti

- Il ciclo DAgger da solo insegna a imitare le policy esperte. La rietichettatura controfattuale permette di
  superarle, ma solo dove un'alternativa provata per 1 s e seguita dall'esperto per 20 s è migliore: è una ricerca
  locale, non un'ottimizzazione dell'intero episodio.
- Con il controller l'esperto continua a ragionare sugli stati prodotti dal modello. Il suo stato interno segue le
  azioni eseguite (`retract` e `adopt`, §2), ma l'etichetta resta la scelta dell'esperto in stati che da solo non
  avrebbe raggiunto: è un'etichettatura approssimata quando le traiettorie divergono a lungo. Gli episodi
  registrati prima di `adopt` (r0, seed 20000 del v3) hanno ancora lo stato dell'esperto ("harness precedente").
- L'inferenza è il collo di bottiglia: un episodio di 90 s con decine di agenti richiede alcuni minuti.
- In CARLA i tipi di veicolo SUMO (`agent`, `legacy`) non hanno un blueprint corrispondente: il bridge sceglie un
  modello 3D a caso; i colori di SUMO sono invece sincronizzati.
