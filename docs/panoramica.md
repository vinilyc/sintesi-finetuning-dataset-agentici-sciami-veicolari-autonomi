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
4. **Bilanciamento** del solo train: al massimo 3000 esempi per (scenario, manovra), perché `maintain_speed`
   domina. Validazione e test restano con la distribuzione naturale.

**Formati.** Due formati chat, con lo stesso prompt:
- **instruct**: la risposta è solo il JSON della decisione;
- **Chain-of-Thought**: la risposta è il ragionamento tipizzato e poi la decisione.

Il prompt contiene **solo ciò che l'agente sa** in quel momento: scena, messaggi, memoria. Non contiene mai le
opzioni, le priorità o l'esito.

**Numeri (versione 1.7.0).** 300 episodi e 552.030 decisioni grezze, che diventano 291.834 dopo la riduzione.
Il train ha 36.830 esempi.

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

In 1.7.0 cambia **solo il testo**: le decisioni sono identiche alla 1.6.0, verificato rigenerando tutti gli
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
- **DVC** (`dvc.yaml`, `dvc.lock`): ogni stage (generate, build, validate, qa, qa2, benchmark, train_phi3_*) dichiara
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
- **v2 e v3** usano LoRA su base bf16, sulla GPU del server.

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

## 8. I tre modelli Phi-3 e perché ognuno nasce dagli errori del precedente

| Modello | Dati | Che cosa è emerso |
|---|---|---|
| **Round 0** (QLoRA) | 16.000 decisioni CoT (dataset 1.6.0) | ha imparato il formato del ragionamento, ma davanti a una domanda risponde con una decisione di guida ("stop" a "qual è il veicolo più vicino?"); copia etichette e priorità; va in loop sugli elenchi lunghi |
| **v2** (bf16) | 12.000 decisioni (1.7.0, con i conti) + 4.000 domande (S1, S3, T1, T2, con parafrasi e coppie controfattuali) | 0,98 sui tipi di domanda addestrati, 0,787 sulle manovre; sui tipi mai visti, sopra il caso solo dove servono operazioni già viste (T3, T4), a caso su S2, S4, T5 |
| **v3** (bf16) | stesse 12.000 decisioni + domande 2.0.0: le 4 di prima + 7 **primitive** | da valutare: deve comporre le operazioni di base sulle domande mai viste ([phi3_v3.md](addestramento/phi3_v3.md)) |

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

**Risultati attuali** (accuratezza sulle 1.346 domande):

| | Phi-3 base | Round 0 | v2 |
|---|---|---|---|
| Tutte | 0,432 | 0,212 | **0,717** |
| Tipi addestrati (S1, S3, T1, T2) | 0,408 | 0,302 | **0,983** |
| Tipi esclusi (S2, S4, T3, T4, T5) | 0,451 | 0,140 | **0,505** |
| Manovra (600 scene) | 0,162 | 0,722 | **0,787** |

Come leggerli:
- il round 0 è **peggio del base** sulle domande, perché ha visto un solo compito (guidare) e risponde a tutto
  con una manovra;
- il v2 risolve il problema sui tipi addestrati e migliora anche le manovre (p = 8·10⁻⁵ contro il round 0);
- sui tipi esclusi il v2 è a 0,505, poco sopra il caso (circa 0,47). È il limite che il v3 deve superare.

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
3. si esegue **la risposta del modello**.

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

**Risultati del round 0 all'incrocio** (5 episodi: nominale + 4 edge case):
- 2 collisioni e 20 agenti che non completano l'attraversamento, contro 0 e 0 dell'esperto;
- tempo perso +479 s per episodio, intervallo [−61; +1019]: con 5 episodi non è significativo;
- in un caso (veicoli non connessi) fa meglio dell'esperto: 203 s contro 342 s.

La valutazione del v2 su questi episodi è stata interrotta per lasciare la GPU all'addestramento del v3. Finito
il benchmark del v3, esperto, round 0, v2 e v3 guideranno insieme gli stessi episodi.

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

- **Test**: 212 test con pytest, unitari e di integrazione con SUMO. Coprono:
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
  "quale braccio è alla mia destra" e risponde a caso. Il v3 verifica se insegnare le operazioni di base basta a
  comporle.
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
- Cinque tipi non sono mai addestrati.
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
