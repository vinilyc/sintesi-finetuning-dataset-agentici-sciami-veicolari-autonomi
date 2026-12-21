# Panoramica del progetto: come funziona e perché è fatto così

Questo documento spiega il progetto dall'inizio alla fine: che cosa fa ogni parte, come è implementata, perché è
stata scelta quella soluzione e con quali numeri è stata verificata. I dettagli di ogni parte sono nei documenti
collegati; qui c'è il filo che li tiene insieme.

---

## 1. Il problema e l'idea

**Problema.** Un veicolo autonomo connesso deve decidere ogni mezzo secondo: accelerare, frenare, cambiare
corsia, dare la precedenza, mandare un messaggio agli altri. Per addestrare un modello linguistico a farlo servono
molti esempi di decisioni **corrette e spiegate**. Non esistono dataset reali di questo tipo: le flotte reali non
registrano il ragionamento, e i casi pericolosi sono rari.

**Idea.**
1. Si simula il traffico (SUMO).
2. Si fanno guidare i veicoli da **policy esperte a regole** che, a ogni decisione, scrivono che cosa
   percepiscono, come ragionano e che cosa fanno.
3. Quelle tracce diventano un dataset di fine-tuning.
4. Si addestra un modello piccolo (Phi-3-mini, 3,8 miliardi di parametri) a riprodurre il ragionamento e la
   decisione.
5. Lo si valuta in due modi: con domande di ragionamento spaziale e temporale, e facendogli guidare davvero i
   veicoli in simulazione.

Il valore è nella **pipeline**: ogni passo è automatico, riproducibile (stessi semi → stessi dati) e
controllato (metriche di qualità con soglie, test, versionamento).

| Obiettivo della proposta | Dove è coperto |
|---|---|
| O1–O2 modello agentivo e scenari | §2, §3 |
| O3 sintesi del dataset | §4, §5 |
| O4 qualità e versionamento | §6 |
| O5 fine-tuning di un SLM e benchmark spaziale/temporale | §7–§10 |
| O6 agente in simulazione, UML, test | §11–§13 |

---

## 2. Il modello agentivo: percezione → ragionamento → azione

Codice: `src/agents/`. Documento: [modello_agentivo.md](simulazione/modello_agentivo.md).

Ogni veicolo connesso è un **agente**. Ogni 0,5 s esegue un ciclo in quattro passi:

1. **Percezione** (`Perception`):
   - il proprio stato: velocità, accelerazione, corsia, posizione;
   - fino a 8 veicoli vicini rilevati dai sensori, ciascuno con la relazione (davanti, dietro, davanti a
     sinistra…), il gap, la velocità di avvicinamento e il tempo alla collisione (TTC);
   - la strada: limite di velocità, distanza dall'incrocio o dalla fine della corsia;
   - i messaggi V2V ricevuti.

   I sensori hanno rumore gaussiano e occlusioni. Il canale V2V ha portata, perdita di pacchetti e latenza.
   Il veicolo quindi **non vede la verità**, come uno reale.
2. **Aggiornamento della memoria** (`AgentMemory`, `BeliefState`): richieste inviate e risposte, impegni presi
   ("ho promesso di cedere a X"), tempo di attesa, membri del plotone.
3. **Ragionamento** (`Reasoning`), in quattro parti:
   - una sequenza di passi tipizzati: `observe`, `assess_risk`, `recall`, `infer_intent`, `communicate`,
     `consider_options`, `decide`;
   - una valutazione del rischio;
   - un insieme di opzioni;
   - la decisione, che è **l'opzione fattibile con priorità massima**.
4. **Azione** (`Action`): una manovra discreta (`accelerate`, `stop`, `change_lane_left`, `follow`…) con una
   velocità obiettivo e i messaggi da inviare. SUMO la esegue via TraCI (`setSpeed`, `changeLane`).

**Perché a regole e non un modello già esistente?** Le regole danno etichette corrette per costruzione,
riproducibili e spiegabili. Ogni decisione ha la sua giustificazione, scritta nel punto del codice dove viene
calcolata, quindi testo e decisione non possono contraddirsi. Lo schema Pydantic (`src/agents/schema.py`) lo
verifica su ogni record:
- la decisione è l'opzione migliore fra quelle fattibili;
- l'azione implementa la decisione;
- un cambio di corsia corrisponde alla manovra.

**V2V.** I messaggi seguono gli atti comunicativi di FIPA-ACL: un *performative* (`inform`, `request`,
`accept`, `reject`, `warn`) e un *topic* (`crossing`, `merge_gap`, `platoon`…). Così una risposta sa sempre a
quale richiesta risponde (`in_reply_to`), e la qualità del protocollo si può misurare (§6).

**Un record del dataset** è la tupla ⟨percezione, memoria, ragionamento, azione, esito dopo 0,5 s⟩
(`DecisionStep`). L'esito osservato serve a controllare che la decisione abbia avuto l'effetto dichiarato.

---

## 3. Gli scenari di sciame

Codice: `src/simulation/scenarios/`, `configs/scenarios/`. Documento: [scenari.md](simulazione/scenari.md).

| Scenario | Coordinamento | Edge case (casi limite) |
|---|---|---|
| **Fusione di corsie** (rampa → autostrada) | richieste di gap, regola a cerniera, veicoli che aprono spazio | traffico denso, veicoli non cooperativi, perdita di comunicazioni, veicolo lento, corsia di accelerazione corta |
| **Incrocio senza semaforo** | claim di attraversamento con priorità calcolata da ognuno: impegnato > emergenza > attesa > 5 s > ETA minore > precedenza a destra | arrivo simultaneo, mezzo di emergenza, veicoli non connessi, perdita di comunicazioni, occlusione, traffico intenso |
| **Convoglio adattivo** (plotone in autostrada) | legge CACC: $a = k_g (g - g^{\ast}) + k_v (v_{\text{pred}} - v) + a_{\text{pred}}$ | frenata brusca del leader, cut-in, degrado V2V, richiesta di aggancio, limite di velocità |

**Perché tre scenari così diversi.** Coprono i tre tipi di cooperazione: negoziare uno spazio (fusione),
negoziare un ordine (incrocio), mantenere una formazione (convoglio). Ognuno ha regole di precedenza e messaggi
propri.

**Determinismo.** Tutta la casualità di un episodio (parametri, profili dei guidatori, rumore) deriva dal suo
seme, e ogni veicolo ha un generatore casuale proprio. Lo stesso seme ridà lo stesso episodio, bit per bit; un
test lo verifica.

---

## 4. Sintesi del dataset (O3)

Codice: `src/dataset/`, `scripts/generate_dataset.py`, `scripts/build_dataset.py`. Documento:
[sintesi_dataset.md](dataset/sintesi_dataset.md).

**Piano di generazione.** 100 episodi per scenario:
- 15 nominali;
- 8 per ogni edge case da solo, per vederne l'effetto isolato;
- il resto con combinazioni casuali.

La copertura dei casi limite è quindi **garantita dal piano**, non affidata al caso. Gli episodi girano in
parallelo (5 istanze di SUMO) e la generazione è riprendibile.

**Curation**, quattro passi:
1. **Validazione con lo schema**: i record non validi si scartano.
2. **Riduzione della ridondanza**: ogni 0,5 s un agente ripete spesso la stessa decisione. In una sequenza
   uguale si tiene un record ogni 3 s, ma sempre i record "salienti" (risposte, avvisi, rischio alto).
3. **Split per episodio** (80/10/10), stratificato per scenario e tipo di episodio. Due decisioni consecutive
   dello stesso episodio sono quasi identiche: dividendo per record finirebbero una in train e una in test, e la
   valutazione sarebbe gonfiata.
4. **Bilanciamento** del solo train: al massimo 3000 esempi per (scenario, manovra, momento), perché `maintain_speed`
   domina. Il *momento* (dalla 1.8.0, `src/dataset/moments.py`) è la regola rara che la decisione applica, per
   esempio cedere a un mezzo di soccorso: senza, il tetto scartava proprio i casi rari. Validazione e test restano
   con la distribuzione naturale.

**Formati.** Due formati chat, con lo stesso prompt:
- **instruct**: la risposta è solo il JSON della decisione;
- **Chain-of-Thought**: la risposta è il ragionamento tipizzato e poi la decisione.

Il prompt contiene **solo ciò che l'agente sa** in quel momento: scena, messaggi, memoria. Non contiene mai le
opzioni, le priorità o l'esito.

**Numeri (versione 1.8.0).** 300 episodi e 552.030 decisioni grezze, che diventano 291.834 dopo la riduzione.
Il train ha 66.628 esempi (36.830 nella 1.7.0, bilanciata solo per scenario e manovra).

---

## 5. Il dataset è stato corretto dagli errori dei modelli

Ogni versione del dataset nasce da un difetto scoperto addestrando o valutando un modello. È la parte da
raccontare, perché mostra il ciclo dati → modello → analisi degli errori → dati.

| Versione | Difetto osservato | Correzione |
|---|---|---|
| 1.1.0 | lo stesso prompt portava a decisioni diverse: l'esperto usava stato interno non visibile (tempo di attesa, promesse) | memoria dell'agente nel prompt |
| 1.2.0 | il modello copiava la manovra precedente (le etichette consecutive si ripetono): *causal confusion*, in simulazione restava fermo | manovra precedente tolta dal prompt |
| 1.3.0 | un modello piccolo sbagliava a calcolare il gap di sicurezza circa una volta su due | gap di sicurezza scritto accanto a ogni vicino |
| 1.4.0–1.6.0 | stalli in immissione fra veicolo fermo e mainline | protocollo di immissione 2.0 e 3.0 |
| 1.7.0 | il modello copiava etichette ("Risk is low") e priorità costanti ("stop=7") senza fare i conti | il ragionamento mostra i conti (es. `40.0 - 3 x 5.00 = 25.0 m >= safe gap 22.1 m`); elenchi di veicoli di al massimo 3 nomi (con elenchi lunghi il modello andava in loop) |
| 1.8.0 | in closed loop il v3 dava la precedenza a veicoli il cui percorso non incrocia il suo e cedeva il passo senza rallentare; i casi rari (mezzo di soccorso, stallo) avevano poche decine di esempi | il ragionamento dice quali veicoli sono in conflitto e perché (lati del mio percorso) e calcola la velocità per cedere; bilanciamento e scelta delle 12.000 decisioni per momento raro ([report](../reports/quality/dataset_1_8/README.md)) |
| 1.9.0 | nelle prove di regressione il v5 cedeva a veicoli non in conflitto e apriva lo spazio per veicoli della rampa che la regola ignora | il ragionamento nomina i due bracci e il loro lato; nella fusione scrive i confronti anche quando non c'è spazio da aprire ([validazione](../reports/quality/dataset_1_9/validation.md)) |

In 1.7.0, 1.8.0 e 1.9.0 cambia **solo il testo**: le decisioni sono identiche alla versione precedente, verificato
rigenerando tutti gli
episodi.

---

## 6. Qualità e versionamento (O4)

Codice: `src/dataset/quality.py`, `configs/quality.yaml`. Documento: [qualita.md](dataset/qualita.md).
Report: [reports/quality/report.md](../reports/quality/report.md).

La validazione calcola 38 controlli con soglia (**quality gate**). Se uno fallisce, lo stage termina con errore
e la versione del dataset non viene prodotta.

| Dimensione | Esempi di controlli |
|---|---|
| Completezza | 100% dei record valido secondo lo schema; tutte le manovre attese presenti; ≥ 8 episodi per edge case |
| Consistenza | la decisione è l'opzione migliore; il rischio non è minore di quello implicato dal TTC; **accordo decisione-esito** (un `accelerate` ha davvero aumentato la velocità dopo 0,5 s) ≥ 97%; ogni `accept`/`reject` risponde a una richiesta esistente; zero collisioni |
| Bilanciamento | entropia normalizzata delle manovre ≥ 0,6 |
| Realismo | velocità entro 1,1 × limite, accelerazioni in [−9,5; 3] m/s², headway sotto 0,5 s ≤ 2% |
| Separazione degli split | nessun episodio in due split, nessun prompt del test identico a uno del train |

**Esempio di difetto trovato dai controlli.** La prima generazione completa è stata bloccata dal controllo sulle
collisioni: 4 episodi dell'incrocio su 100 avevano un incidente, mai visto nei 30 episodi di prova. L'analisi ha
trovato tre difetti nel protocollo. Per esempio, due veicoli confrontavano dati di istanti diversi e si davano
entrambi la precedenza. Ognuno ha ora un test di regressione.

**Versionamento.**
- **DVC** (`dvc.yaml`, `dvc.lock`): ogni stage (generate, build, validate, qa, qa2, qa3, benchmark, train_phi3_*) dichiara
  input e output. `dvc.lock` ne registra gli hash, e `dvc repro` riesegue solo ciò che è cambiato. Un commit git
  identifica quindi esattamente una versione di dati, codice e configurazione.
- **Schema**: versione nello schema Pydantic, esportato come JSON Schema in `docs/schema/`.

---

## 7. Il modello e il fine-tuning (O5)

Codice: `src/training/sft.py`, `src/training/config.py`, `configs/training_phi3*.yaml`.

**Perché Phi-3-mini.**
- La proposta indica la famiglia (Mistral 7B, Phi-3, LLaMA 3).
- Phi-3-mini (3,8B) è il più piccolo dei tre: entra in 4 bit negli 8 GB della RTX 3070 e in bf16 in una parte
  della L40 condivisa.

**LoRA.** Non si addestrano i 3,8 miliardi di pesi. Accanto a ogni matrice lineare $W$ si aggiunge un termine
di rango basso:

```math
\underbrace{W'}_{d_{\text{out}} \times d_{\text{in}}}
= \underbrace{W}_{d_{\text{out}} \times d_{\text{in}}}
+ \frac{\alpha}{r}\; \underbrace{B}_{d_{\text{out}} \times r}\; \underbrace{A}_{r \times d_{\text{in}}},
\qquad r = 16,\quad \alpha = 32
```

$W$ resta congelata e si addestrano solo $A$ e $B$. Per ogni matrice sono $r (d_{\text{in}} + d_{\text{out}})$
parametri invece di $d_{\text{in}} \cdot d_{\text{out}}$:

| Matrice (per strato) | $d_{\text{in}}$ | $d_{\text{out}}$ | Parametri LoRA $r (d_{\text{in}} + d_{\text{out}})$ |
|---|---|---|---|
| `qkv_proj` | 3072 | 9216 | 196.608 |
| `o_proj` | 3072 | 3072 | 98.304 |
| `gate_up_proj` | 3072 | 16384 | 311.296 |
| `down_proj` | 8192 | 3072 | 180.224 |
| **Totale per strato** | | | **786.432** |

Su 32 strati sono **circa 25,2 milioni di parametri, lo 0,66%** del modello.

Vantaggi: poca memoria, addestramento veloce, e il modello base resta intatto. L'adapter è un file di 50 MB
(pesi in bf16, round 0) o 100 MB (in float32, v2).

**QLoRA contro LoRA bf16.**
- **Round 0** usa QLoRA: il modello base è quantizzato a 4 bit (NF4) e congelato, e l'adapter si addestra in
  bf16. Così entra nella GPU da 8 GB.
- **v2, v3 e v4** usano LoRA su base bf16, sulla GPU del server.

L'esperimento NF4 lo motiva: l'adapter del v2, addestrato su base bf16 e applicato alla base in 4 bit, peggiora
in modo significativo:
- domande mai viste: 0,505 → 0,413 (McNemar p = 3·10⁻⁶);
- manovre: 0,787 → 0,755 (p = 0,013).

L'adapter impara una correzione *dei pesi su cui è stato addestrato*. Se i pesi cambiano (la quantizzazione
sposta ogni peso al più vicino dei 16 livelli NF4), la correzione non è più quella giusta. Il round 0, addestrato
e usato in NF4, è invece coerente.

**Impostazioni** (uguali per tutti i modelli Phi-3, così sono confrontabili):
- 1 epoca, learning rate 2·10⁻⁴, batch effettivo 16 (1 × 16 passi di accumulazione), warmup 3%;
- contesto 4096 token;
- **la loss è calcolata solo sulla risposta**, non sul prompt: il modello impara a rispondere, non a ripetere
  la scena;
- gli esempi più lunghi del contesto vengono scartati, non troncati, perché un ragionamento troncato
  insegnerebbe risposte senza conclusione.

---

## 8. I modelli Phi-3 e perché ognuno nasce dagli errori del precedente

| Modello | Dati | Che cosa è emerso |
|---|---|---|
| **Round 0** (QLoRA) | 16.000 decisioni CoT (dataset 1.6.0) | ha imparato il formato del ragionamento, ma davanti a una domanda risponde con una decisione di guida ("stop" a "qual è il veicolo più vicino?"); copia etichette e priorità; va in loop sugli elenchi lunghi |
| **v2** (bf16) | 12.000 decisioni (1.7.0, con i conti) + 4.000 domande (S1, S3, T1, T2, con parafrasi e coppie controfattuali) | 0,98 sui tipi di domanda addestrati, 0,787 sulle manovre; sui tipi mai visti, sopra il caso solo dove servono operazioni già viste (T3, T4), a caso su S2, S4, T5 |
| **v3** (bf16) | stesse 12.000 decisioni + domande 2.0.0: le 4 di prima + 7 **primitive** | 0,765 sulle domande (S4 e T3 salgono), 0,805 sulle manovre; resta al livello del caso su S2 (0,22) e T5 (0,527). In closed loop (seed 20000) perde quanto l'esperto, ma cede il passo a veicoli non in conflitto e senza rallentare ([phi3_v3.md](addestramento/phi3_v3.md)) |
| **v4** (bf16) | 12.000 decisioni del dataset 1.8.0 (ragionamento riscritto, fino a 250 righe per ogni momento raro) + domande 3.0.0 (qa2 + primitive P8-P11) | 0,829 sulle domande, 0,837 sulle manovre; S2 0,90, T5 0,667, ma T3 scende a 0,673 e nel convoglio inventa la perdita del V2V. Closed loop in corso ([phi3_v4.md](addestramento/phi3_v4.md)) |

Il **v4** (bf16) usa 12.000 decisioni del dataset 1.8.0, scelte in modo da dare a ogni momento raro fino a 250
esempi, e le domande 3.0.0 (`data/qa3`): quelle del v3 più le procedure di S2 e T5 (P8-P11). Dati, risultati e
analisi sono in [phi3_v4.md](addestramento/phi3_v4.md).

**Le domande di addestramento** (`src/dataset/qa.py`) sono la parte originale del lavoro su O5. Tre
accorgimenti contro la memorizzazione:
1. **Tipi addestrati e tipi esclusi.** Alcuni tipi di domanda non entrano mai nell'addestramento. Se il modello
   migliora anche su quelli, ha imparato un procedimento; se no, ha imparato solo le domande.
2. **Parafrasi e opzioni mescolate.** Tre formulazioni per tipo, mai quella del benchmark, e opzioni in ordine
   casuale.
3. **Coppie controfattuali.** È la stessa scena con un solo numero cambiato quanto basta a ribaltare la risposta.
   La risposta non si indovina dal tipo di scena: bisogna leggere quel numero.

**Le primitive del v3.** Ogni domanda mai vista è la **composizione** di operazioni elementari:
- S2 ("ag_x arriva da destra?") = leggere da quale braccio arriva (P2) + quale braccio è alla mia destra (P1);
- S4 (spazio per cambiare corsia) = quali veicoli sono in quella corsia (P4) + sono **tutti** oltre il gap
  sicuro (P5);
- T3 = il mio tempo (T2) + confronto di ETA (P3);
- T4 = il gap sta calando (P7) + proiezione (T1);
- T5 = spazio percorso in 3 s con l'accelerazione (P6).

Le primitive si addestrano, le composizioni no: il benchmark misura se il modello **applica le basi a domande
nuove**. Un test verifica che comporre P2 e P1 dia esattamente la risposta di S2.

Ogni risposta si apre ora con "Asked: …", il criterio della domanda in parole semplici. Il v2, davanti a una
domanda nuova, ricadeva nel ragionamento di guida. Con il criterio scritto per primo, i passi successivi
dipendono dalla domanda.

---

## 9. Il benchmark di ragionamento spaziale e temporale (O5)

Codice: `src/benchmark/`. Documento: [benchmark.md](addestramento/benchmark.md).

**Costruzione.**
- Le domande sono generate dagli **episodi di test**, mai visti in addestramento: 1.346 domande in 9 tipi.
- Ogni domanda mostra la scena esattamente come nel prompt di addestramento, poi la domanda con le opzioni.
- **La risposta giusta è calcolata dal codice sugli stessi numeri arrotondati che il prompt mostra**, quindi
  ogni domanda si verifica a mano.

| Tipo | Domanda | Blocco |
|---|---|---|
| S1 | veicolo più vicino | spaziale |
| S2 | un veicolo arriva da destra, sinistra o di fronte? | spaziale |
| S3 | quanti veicoli sono sotto il gap sicuro? | spaziale |
| S4 | c'è spazio per cambiare corsia? | spaziale |
| T1 | a velocità costanti, fra 3 s il gap sarà sotto quello sicuro? | temporale |
| T2 | quanto manca all'incrocio o alla fine della corsia? | temporale |
| T3 | chi arriva prima all'incrocio, io o X? | temporale |
| T4 | fra 3 s il gap sarà minore o maggiore? (verificato sulla traccia SUMO) | temporale, previsione |
| T5 | entrerò nell'incrocio entro 3 s? (verificato sulla traccia SUMO) | temporale, previsione |

**Contro le risposte banali o ambigue.**
- Esclusi i quasi-pareggi, con un margine per tipo (es. 6 m per il "più vicino", 1,5 s per l'ordine di
  arrivo).
- Risposte bilanciate: rispondere sempre la stessa opzione non paga.
- Al massimo una domanda per istante di un agente, così non ci sono fotogrammi quasi identici.

**Metriche.**

*Accuratezza con intervallo di Wilson al 95%.* Con $n$ domande, $\hat p$ la quota di risposte corrette e
$z = 1{,}96$:

```math
\text{centro} = \frac{\hat p + \dfrac{z^2}{2n}}{1 + \dfrac{z^2}{n}},
\qquad
\text{semiampiezza} = \frac{z}{1 + \dfrac{z^2}{n}} \sqrt{\frac{\hat p\,(1 - \hat p)}{n} + \frac{z^2}{4n^2}}
```

È più affidabile dell'intervallo normale vicino a 0 e a 1 e con $n$ piccolo.

*Test di McNemar esatto*, per confrontare due modelli sulle stesse domande. Contano solo le coppie discordanti:
$b$ = giuste solo per A, $c$ = giuste solo per B. Se i modelli fossero equivalenti:

```math
b \sim \text{Binomiale}\!\left(b + c,\ \tfrac{1}{2}\right),
\qquad
p = 2\, P\big(X \le \min(b, c)\big)
```

È il test corretto per misure **appaiate**: due accuratezze sulle stesse domande non sono campioni
indipendenti.

Le altre metriche:
- **struttura percezione-ragionamento-azione e fedeltà della percezione**: quota dei numeri citati nei passi
  `observe` presenti davvero nella scena, cioè l'assenza di allucinazioni;
- **categoria A (azione)**: la manovra scelta su 600 scene fisse di test.

**Risultati attuali** (accuratezza sulle 1.346 domande; le procedure di S2 e T5 sono addestrate solo nel v4,
con le primitive P9 e P11, quindi per il v4 restano esclusi solo S4, T3 e T4):

| | Phi-3 base | Round 0 | v2 | v3 | v4 |
|---|---:|---:|---:|---:|---:|
| Tutte | 0,432 | 0,212 | 0,717 | 0,765 | **0,829** |
| Spaziali (S1-S4) | 0,440 | 0,206 | 0,674 | 0,716 | **0,891** |
| Temporali (T1-T5) | 0,425 | 0,217 | 0,751 | **0,805** | 0,779 |
| S1 veicolo più vicino | 0,660 | 0,513 | **0,993** | **0,993** | 0,987 |
| S2 lato di arrivo | 0,280 | 0,053 | 0,247 | 0,220 | **0,900** |
| S3 quanti sotto il gap sicuro | 0,250 | 0,243 | 0,986 | **0,993** | 0,973 |
| S4 spazio per cambiare corsia | 0,567 | 0,013 | 0,473 | 0,660 | **0,707** |
| T1 gap tra 3 s sotto quello sicuro | 0,453 | 0,367 | 0,980 | **0,987** | 0,967 |
| T2 tempo all'incrocio o a fine corsia | 0,264 | 0,081 | 0,973 | **0,986** | 0,980 |
| T3 chi arriva prima | 0,527 | 0,160 | 0,653 | **0,840** | 0,673 |
| T4 gap tra 3 s minore o maggiore | 0,433 | 0,173 | 0,627 | **0,687** | 0,613 |
| T5 entro nell'incrocio entro 3 s | 0,447 | 0,300 | 0,527 | 0,527 | **0,667** |
| Lane merge | 0,487 | 0,180 | 0,808 | **0,917** | 0,870 |
| Incrocio | 0,398 | 0,181 | 0,646 | 0,679 | **0,807** |
| Convoglio | 0,453 | 0,333 | 0,793 | 0,808 | **0,837** |
| Risposte leggibili (parse rate) | 0,915 | 0,452 | 0,949 | 0,958 | **0,984** |
| Struttura percezione-ragionamento-azione | 0,851 | 0,787 | 0,965 | 0,973 | **0,992** |

Come leggerli:
- il round 0 è **peggio del base** sulle domande, perché ha visto un solo compito (guidare) e risponde a tutto
  con una manovra;
- il v2 risolve il problema sui tipi addestrati; il v3 aggiunge le primitive e sale sui tipi esclusi S4 e T3
  (0,717 → 0,765 nel complesso, p = 0,0001), ma resta al livello del caso su S2 e T5;
- il v4 sale a 0,829 (McNemar contro il v3: p < 0,0001), soprattutto su S2 (0,220 → 0,900) e T5 (0,527 → 0,667),
  di cui però ha visto la procedura. Sui tipi esclusi il quadro è misto: S4 sale senza significatività
  (p = 0,42), T4 scende senza significatività (p = 0,135), **T3 scende** da 0,840 a 0,673 (p = 0,0015). Il v4
  applica ai tempi di T3 lo schema delle nuove primitive sulle distanze ("X m >= Y m: I get there"), dove il valore
  più grande vince. Una sonda causale lo conferma: il v3 addestrato ancora con le sole righe P10/P11 scende su T3
  a 0,380, lo stesso v3 con altrettanti passi sul proprio mix sale a 0,867 ([phi3_v4.md](addestramento/phi3_v4.md),
  §6.1). Calano di poco anche i tipi addestrati
  (8 domande perse, 0 guadagnate, p = 0,008) e lane merge (p = 0,029).

**Benchmark delle azioni** (600 scene fisse di test; 42 prompt dell'incrocio non entrano nel contesto per
nessun modello e contano come risposte non leggibili):

| | Phi-3 base | Round 0 | v2 | v3 | v4 |
|---|---:|---:|---:|---:|---:|
| Manovra | 0,162 | 0,722 | 0,787 | 0,805 | **0,837** |
| Manovra, accuratezza bilanciata | 0,156 | 0,722 | 0,755 | 0,770 | **0,799** |
| Accordo completo (manovra, velocità, messaggi) | 0,122 | 0,683 | 0,755 | 0,773 | **0,805** |
| Messaggi | 0,210 | 0,900 | 0,903 | **0,910** | **0,910** |
| MAE della velocità obiettivo (m/s, più basso è meglio) | 1,124 | 0,235 | **0,157** | 0,162 | 0,179 |
| Risposte leggibili (parse rate) | 0,763 | 0,915 | 0,915 | 0,923 | **0,928** |
| Lane merge, manovra | 0,223 | 0,730 | 0,828 | 0,860 | **0,902** |
| Lane merge, accordo completo | 0,163 | 0,707 | 0,795 | 0,833 | **0,893** |
| Incrocio, manovra | 0,158 | 0,599 | 0,665 | 0,680 | **0,721** |
| Incrocio, accordo completo | 0,121 | 0,563 | 0,636 | 0,654 | **0,710** |
| Convoglio, manovra | 0,053 | **1,000** | **1,000** | **1,000** | 0,991 |
| Convoglio, accordo completo | 0,044 | 0,929 | **0,965** | 0,947 | 0,867 |

Come leggerli:
- il v4 sceglie la manovra giusta più spesso del v3 (0,805 → 0,837, p = 0,008), soprattutto in lane merge;
- all'incrocio riconosce meno spesso quando cedere il passo (yield 15/20 → 10/20; 4 dei 5 persi vengono dallo
  stesso episodio);
- nel convoglio perde accordo sulla velocità (0,947 → 0,867, p = 0,022): in 11 scene dichiara perso il V2V del
  predecessore quando è fresco e passa all'ACC con i soli sensori. Viene dal bilanciamento per momento del
  dataset 1.8.0, che ha decuplicato le righe di quel caso nel sottoinsieme di addestramento;
- nessuno di questi p resiste alla correzione di Holm sugli 8 test fatti, e le scene sono raggruppate per
  episodio: la direzione è chiara, l'entità va presa con cautela.

---

## 10. Inferenza

Codice: `src/training/inference.py`.

**Decodifica greedy a batch, con cache K/V statica.**
- **Greedy**: a ogni passo si sceglie il token più probabile, quindi le risposte sono riproducibili.
- **A batch**: tutti gli agenti che decidono nello stesso istante passano insieme.
- **Cache K/V**: chiavi e valori dell'attenzione dei token già letti si conservano, invece di ricalcolarli a
  ogni token.

Phi-3-mini non condivide le teste K/V (niente *grouped-query attention*). La cache costa quindi:

```math
\underbrace{2}_{K,\,V} \times \underbrace{32}_{\text{strati}} \times \underbrace{3072}_{d_{\text{model}}}
\times \underbrace{2\ \text{byte}}_{\text{bf16}} \approx 0{,}4\ \text{MB per token}
```

cioè **circa 1,6 GB per sequenza a 4096 token**. Per questo si usa un'unica cache della dimensione del batch
massimo, e sulla 3070 batch 1–2.

Per Qwen (0,5B) ogni passo di decodifica è registrato in un **CUDA graph**: si elimina l'overhead di Python e
del lancio dei kernel, e un token passa da ~60 ms a ~16 ms per tutto il batch. Un test verifica che il
risultato sia identico alla generazione standard.

---

## 11. L'agente in simulazione e la valutazione in closed loop (O6)

Codice: `src/training/controller.py`, `src/training/final_eval.py`, `scripts/run_learned.py`.

**Come il modello guida.** Il runner degli episodi accetta un `DecisionController`. A ogni istante:
1. l'esperto ragiona comunque, e la sua decisione è l'etichetta di confronto;
2. il modello riceve lo stesso prompt e risponde;
3. si esegue **la risposta del modello**. Prima si tolgono i messaggi preparati dall'esperto (`retract`) e lo
   stato che il suo ragionamento aveva cambiato, come un impegno ad attraversare o una richiesta a cui crede di
   aver risposto (`adopt`): il prompt successivo mostra ciò che è stato davvero fatto.

**Due interventi, sempre contati:**
- **risposta non valida** (JSON rotto, manovra inesistente, risposta a un messaggio mai ricevuto): si esegue
  l'azione dell'esperto;
- **shield di sicurezza**: se l'esperto vede un rischio critico e il modello non frena, si frena.

Contarli impedisce che un buon punteggio nasconda un modello che si regge sugli interventi.

**Valutazione finale** (`scripts/final_eval.py`).
- Esperti e modelli guidano **gli stessi episodi**, con semi mai usati altrove (20000+).
- Opzione `--isolated`: un episodio per ogni edge case che cambia chi passa per primo.
- Metriche: collisioni, compiti non completati (veicoli mai arrivati), tempo perso, quasi-collisioni, accordo
  con l'esperto.

**Tempo perso.** Per ogni veicolo e ogni passo $\Delta t$ si somma il tempo perso rispetto a guidare al limite:

```math
T_{\text{perso}} = \sum_{\text{veicoli}} \sum_{t} \Delta t \cdot \max\!\left(0,\ 1 - \frac{v_t}{v_{\text{limite}}}\right)
```

Conta anche i veicoli ancora in coda a fine episodio, a differenza del ritardo medio, che conta solo chi è
arrivato. Un modello che blocca l'incrocio sembrerebbe quindi migliore col ritardo medio e
peggiore, giustamente, col tempo perso.

**Differenza appaiata.** Il tempo perso varia molto da un episodio all'altro (all'incrocio da 22 a 840 s per
l'esperto). Si confrontano allora due modelli **episodio per episodio** sullo stesso seme:

```math
d_i = \text{KPI}_{B,i} - \text{KPI}_{A,i},
\qquad
\text{intervallo al 95\%:}\quad \bar d \pm 1{,}96\, \frac{s_d}{\sqrt{n}}
```

Il numero di episodi si sceglie con la potenza del test. Per vedere all'80% una differenza $\delta$ servono

```math
n \approx \left(\frac{(z_{0{,}975} + z_{0{,}8})\, s_d}{\delta}\right)^{2} = \left(\frac{2{,}8\, s_d}{\delta}\right)^{2}
```

episodi. All'incrocio $s_d \approx 435$ s, quindi per una differenza di:
- 480 s bastano circa 7 episodi;
- 200 s ne servono circa 40;
- 100 s ne servono circa 150.

**Risultati in closed loop finora** (¹ = prodotto prima della correzione dell'harness, "harness precedente"; il
v3 sui seed 20000-20004 mescolerà quindi le due versioni, e un confronto tra v4 e round 0 sugli stessi seed
mescola il modello e la correzione):

| | Esperto | Phi-3 base | Round 0 | v3 | v4 |
|---|---:|---:|---:|---:|---:|
| Lane merge nominale (seed 20000), tempo perso | 34,4 s | 37,0 s¹ | 39,2 s¹ | | in corso |
| Convoglio nominale (seed 20000), errore RMS del gap | 2,38 m | | 0,56 m¹ | | in corso |
| Incrocio, seed 20000, tempo perso | 324,9 s | | 1533,8 s¹ | 325,1 s¹ | in corso |
| Incrocio, seed 20000-20004, collisioni | 0 | | 2¹ | in corso | in corso |
| Incrocio, seed 20000-20004, agenti che non completano l'attraversamento | 0 | | 20¹ | in corso | in corso |
| Incrocio, seed 20000-20004, tempo perso medio per episodio | 403,3 s | | 882,0 s¹ | in corso | in corso |

Come leggerli:
- all'incrocio il round 0 ha 2 collisioni (arrivo simultaneo, mezzo di soccorso) e 20 agenti che non completano
  l'attraversamento. La differenza di tempo perso con l'esperto, +479 s per episodio con intervallo [−286; +1244],
  con 5 episodi non è significativa; con i veicoli non connessi il round 0 fa meglio dell'esperto (203 s contro
  342 s);
- sul seed 20000 il v3 perde quanto l'esperto (325,1 s contro 324,9 s), con 0 collisioni;
- **correzione dell'harness.** L'esperto ragiona su ogni stato per produrre l'etichetta, e il suo ragionamento
  aggiornava la memoria come se la sua azione fosse stata eseguita: un impegno a passare all'incrocio, un beacon
  o una promessa in lane merge, l'ammissione di un veicolo nel convoglio. Il prompt successivo mostrava quindi
  fatti mai avvenuti. Ora `adopt()` allinea quello stato all'azione davvero eseguita, in tutti e tre gli scenari
  ([phi3_v4.md](addestramento/phi3_v4.md), §7). I risultati dell'esperto non cambiano; i vecchi closed loop del
  round 0 in lane merge e nel convoglio non sono confrontabili con quelli nuovi.

**Valutazione in corso** (nessun risultato del v4 in closed loop è ancora disponibile):
- incrocio, seed 20000-20004: v4, poi v3 sui seed 20001-20004, accanto ai risultati già prodotti di esperto e
  round 0;
- convoglio e lane merge: nominale e i 5 casi limite di ciascuno (seed 20000-20005), solo esperto e v4;
- incrocio: perdita di comunicazioni (seed 20005) e occlusione (seed 20006), solo esperto e v4.

Un episodio per caso limite dà un risultato per caso, non una statistica. I criteri sono stati fissati prima dei
risultati: sui seed 20000-20004 dell'incrocio nessuna collisione, meno compiti falliti e teletrasporti del round 0, meno
occorrenze dei tre errori di guida mirati dal v4, tempo perso non peggiore.

---

## 12. Estensione: auto-miglioramento in closed loop (con Qwen2.5-0.5B)

Codice: `src/training/loop.py`, `src/training/counterfactual.py`. Documento:
[fine_tuning.md](addestramento/fine_tuning.md).

Oltre la proposta, sulla fusione di corsie, con un modello da 0,5B (veloce in simulazione):
1. **DAgger**: il modello guida; negli stati che *lui* ha visitato si registra l'etichetta dell'esperto; si
   riaddestra sugli errori più un replay del dataset originale, contro l'oblio catastrofico. Il modello impara
   dagli stati in cui finisce per colpa propria, che l'esperto da solo non visiterebbe mai (*covariate shift*).
2. **Gate**: il nuovo modello sostituisce il vecchio solo se migliora sul benchmark e non aumenta collisioni né
   compiti falliti. Il gate sul tempo perso usa il test appaiato unilaterale (z = 1,645).
3. **Rietichettatura controfattuale**: da un checkpoint dell'episodio si provano le alternative per 1 s, poi
   l'esperto guida per 20 s. Se un'alternativa perde meno tempo senza rischi, diventa la nuova etichetta. È il
   modo per andare **oltre** l'esperto, non solo imitarlo.

Risultato: lo score del benchmark (decisioni corrette ed eseguite dal modello) passa da 0,72 a 0,97 in 5 round,
con 0 collisioni. Nella valutazione finale su semi nuovi, il modello del ciclo con il protocollo 3.0 perde quanto
l'esperto: +0,89 s per episodio, intervallo [−9,8; +11,6].

---

## 13. Ingegneria del software (O6)

- **Test**: oltre 300 test con pytest, unitari e di integrazione con SUMO. Coprono:
  - lo schema e la coerenza dei record;
  - le policy (ogni difetto trovato ha il suo test di regressione);
  - la riproducibilità degli episodi;
  - la generazione del benchmark e i suoi margini;
  - le primitive e la loro composizione;
  - la separazione fra tipi addestrati ed esclusi;
  - il decoder.
- **UML**: [architettura.md](uml/architettura.md). I diagrammi richiesti dalla proposta sono in notazione UML
  (PlantUML):
  - componenti;
  - tre sequenze: passo esperto, decisione del modello, addestramento con valutazione.

  In Mermaid ci sono pipeline, package, moduli e classi.
- **CI/CD** (`.github/workflows/ci.yml`, GitHub Actions). A ogni push e pull request:
  - test unitari e di integrazione con SUMO;
  - controllo che il JSON Schema corrisponda al codice;
  - validità della pipeline DVC;
  - una mini-pipeline dei dati (6 episodi → dataset → report di qualità), pubblicata come artefatto scaricabile.
- **Configurazione dichiarativa**: ogni esperimento è un file YAML validato da Pydantic (un campo sconosciuto è
  un errore).
- **Riproducibilità**: semi ovunque, DVC per i dati, uno stato riprendibile per ogni processo lungo (benchmark,
  closed loop, ciclo).

---

## 14. Limiti, detti apertamente

- **Sim-to-real.** SUMO simula il traffico microscopico, non sensori realistici; CARLA è solo visualizzazione.
- **Il ragionamento nasce da template.** È corretto e fedele alla decisione, ma lessicalmente poco vario. Il
  modello impara procedure, non linguaggio libero.
- **Il contesto di 4096 token** non basta per gli incroci più congestionati: 42 scene su 600 sono escluse e
  contate a parte.
- **I modelli piccoli generalizzano poco.** Ciò che non è nei dati non emerge da solo: il v2 non ha mai visto
  "quale braccio è alla mia destra" e risponde a caso. Insegnare le operazioni di base aiuta solo in parte: il v3
  sale su S4 e T3 ma non su S2 e T5, e quando il v4 impara le procedure di S2 e T5 le applica anche a T3, dove il
  confronto ha il verso opposto (trasferimento negativo, provato con una sonda causale).
- **Pochi episodi in closed loop** per i modelli Phi-3, lenti in inferenza: le differenze piccole non sono
  rilevabili, e lo si dice con la potenza del test.

---

## 15. Domande probabili e risposte brevi

**Perché un dataset sintetico e non reale?** Servono il ragionamento e i casi rari, che i dati reali non hanno.
In simulazione si controllano gli edge case e ogni etichetta è corretta per costruzione.

**Come sai che le etichette sono giuste?**
- Lo schema verifica la coerenza interna.
- 38 controlli verificano la coerenza con la simulazione: l'esito osservato conferma l'azione nel 99% dei casi,
  ci sono zero collisioni e i protocolli sono rispettati.

**Il modello ha visto le domande del benchmark?** No.
- Le domande vengono dagli episodi di test, separati per episodio.
- Le domande di addestramento usano altre formulazioni.
- Cinque tipi non sono mai addestrati come domande. Dal v4 però le primitive P9 e P11 insegnano il procedimento di
  S2 e T5, quindi per il v4 restano davvero esclusi solo S4, T3 e T4.
- Un test verifica che i tipi esclusi non entrino nei dati.

**Perché McNemar e non un confronto di accuratezze?** Le due accuratezze sono misurate sulle stesse domande,
quindi non sono indipendenti. McNemar usa solo le domande in cui i modelli differiscono.

**Perché LoRA?** Si addestra lo 0,66% dei parametri, entra in una GPU da consumatore, e il modello base non si
tocca: si possono confrontare più adapter sulla stessa base.

**Perché il v2 in 4 bit va peggio, se il round 0 andava bene in 4 bit?** Il round 0 è stato addestrato sulla
base a 4 bit, il v2 sulla base bf16. L'adapter corregge i pesi su cui è stato addestrato.

**Che cosa hai imparato dagli errori?** Ogni miglioramento è venuto dall'analisi degli errori, non da più dati o
più parametri:
- la memoria mancante nel prompt;
- la manovra precedente copiata;
- le conclusioni senza conti;
- un solo compito;
- le operazioni di base mancanti.
