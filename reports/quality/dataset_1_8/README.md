# Dataset 1.8.0: dati di guida per il v4 (incrocio, casi limite)

Richiesta: il modello deve guidare meglio e gestire bene i casi limite. Le decisioni degli esperti restano
identiche a quelle della 1.7.0; cambiano il testo del ragionamento, il bilanciamento del train e la scelta delle
12 000 decisioni del fine-tuning. In più è stato corretto un difetto del simulatore in closed loop, che
falsava sia i prompt sia le etichette negli stati visitati dal modello.

| documento | contenuto |
|---|---|
| `README.md` (questo) | diagnosi, modifiche, verifiche, limiti |
| `validation.md`, `validation.json` | esito dei controlli automatici (generato da `scripts/validate_reasoning.py`) |

## Diagnosi in closed loop

Valutazione all'incrocio non semaforizzato, scenari di prova con seed 20000 e successivi (il train usa i seed
1000-3099). r0 è stato valutato su 5 episodi (seed 20000-20004, 14 609 decisioni); v3 finora solo sul seed 20000.
Il seed 20000 è l'unico episodio confrontabile tra i due.

| seed 20000 | r0 (dataset 1.6.0) | v3 (dataset 1.7.0 + qa2) |
|---|---|---|
| accordo con l'esperto sulla manovra | 0,735 | 0,871 |
| collisioni | 0 | 0 |
| teletrasporti (stallo di 60 s) | 3 | 1 |
| agenti non arrivati a t = 180 s | 2 | 0 |
| tempo perso totale | 1533,8 s | 325,1 s |
| coppie che si cedono il passo a vicenda (stallo) | 8 | 1 |
| in coda dietro un veicolo fermo: il modello si ferma, l'esperto avanza | 245 | 2 |
| primo della fila: il modello si ferma, l'esperto passa | 184 | 77 |
| righe di priorità su veicoli il cui percorso non incrocia il mio | 48 % (su 5 episodi) | 641/1097 (58 %) |
| frenate dell'esperto a rischio alto o critico non seguite | 11/77 | 52/99 |
| "yield" del modello con velocità obiettivo pari a quella attuale | | 216/308 |

v3 ha risolto gran parte dei problemi di coda e di stallo del r0, che venivano da regole scritte senza valori
(dataset 1.6.0). Restano due difetti, che sono proprio il meccanismo delle due collisioni del r0 (seed 20001 e
20002):

1. **Precedenza a veicoli che non sono in conflitto.** Il modello cita come prioritari veicoli il cui percorso
   non incrocia il suo. Il testo dell'esperto non diceva mai *perché* un veicolo è in conflitto: elencava solo
   quelli in conflitto, lasciando implicita la geometria.
2. **Cedere il passo senza rallentare.** In entrambe le collisioni il veicolo che doveva cedere ha scelto
   `yield` ma ha tenuto come obiettivo la velocità attuale (12,78 e 14,58 m/s), mentre l'esperto scendeva verso
   la velocità che lo ferma prima della linea. Il testo dell'esperto non mostrava il calcolo di quella velocità.

I casi rari erano quasi assenti dalle 12 000 decisioni di v2/v3. Il bilanciamento per (scenario, manovra), con un
tetto di 3000, scartava i momenti rari: il cedere il passo a un mezzo di soccorso passava da 377 a 85 esempi, lo
stallo risolto da 122 a 32. Poi l'estrazione casuale delle 12 000 decisioni ne teneva circa un terzo: v3 ha visto
28 cessioni al mezzo di soccorso, 10 stalli risolti e 20 casi di "impegnato e non più in grado di fermarsi".

### Difetto del simulatore: lo stato ombra dell'esperto

In closed loop l'esperto ragiona su ogni stato per produrre l'etichetta, poi viene eseguita l'azione del
modello. `retract()` toglieva i messaggi dell'esperto, ma non lo stato che il suo ragionamento aveva modificato:
`committed`, `committed_at` e le claim inviate. Nel r0, 62 dei 63 impegni a passare erano dell'esperto mentre il
modello si fermava o cedeva; nel v3 sul seed 20000 erano 12 su 12. Quello stato compariva nel prompt successivo
("committed=True") e il modello lo copiava nelle sue claim V2V, per esempio con il timestamp dell'esperto.

Correzione: `VehicleAgent.adopt(action)` (`src/agents/base.py`, no-op di default), chiamato da `execute()` subito
dopo `retract()` (`src/training/controller.py`). All'incrocio (`IntersectionAgent.adopt`) ripristina lo stato di
impegno di prima del ragionamento e lo aggiorna con la claim del modello: impegnato solo se il modello si è
impegnato, o se lo era già e non ha annunciato altro. Le claim inviate vengono ricostruite da quella del modello,
e l'incrocio risulta liberato (`cleared`) solo se il modello ha mandato il rilascio o lo aveva già fatto.
Quando viene eseguita l'azione dell'esperto, nulla cambia (test
`test_expert_execution_is_unchanged` in `tests/test_policies.py`).

Lo stesso difetto c'era nella fusione di corsie e nel convoglio, e la correzione è stata estesa a entrambi.
`MergeAgent.adopt` riallinea ai messaggi del modello il beacon di immissione (`intent_sent`, `intent_at`), le
richieste a cui ha risposto (`answered`) e la promessa di lasciare spazio (`yielding_to`). `ConvoyAgent.adopt`
fa lo stesso con gli avvisi di cut-in (`cut_in_notified`), le richieste di ingresso a cui ha risposto e, per il
leader, i membri del plotone. `VehicleAgent.replies` ricava dalla risposta del modello quali richieste ha
accettato o rifiutato. Senza la correzione, un modello che resta in silenzio non avrebbe più mandato il beacon,
avrebbe lasciato richieste senza risposta e avrebbe mostrato promesse e ammissioni mai fatte (test
`test_silent_merger_beacons_again_at_the_next_step`, `test_silent_follower_notifies_the_cut_in_later` e
seguenti in `tests/test_policies.py`).

Il closed loop del v3 sui seed 20001-20004 è stato fermato il 2026-12-06 per addestrare il v4, quando ancora
nessun episodio era finito. È ripartito dopo il training e il benchmark del v4, con questa correzione, insieme al
closed loop del v4 (`scripts/final_eval.py`). Il seed 20000 del v3 e tutti gli
episodi del r0 sono stati prodotti prima della correzione: nelle tabelle vanno indicati come "harness
precedente".

## Cosa cambia nei dati

### Testo del ragionamento (stesse decisioni)

`src/agents/policies/intersection.py`:

- **Geometria del percorso.** Prima delle claim attive, l'agente scrive i lati del proprio percorso, per esempio
  "My path N->S: left exit N, arm E, entry S; right arm W". Poi scrive la regola: un percorso che va da un lato
  all'altro, o che esce anch'esso verso la mia uscita, è in conflitto. I veicoli che non sono in conflitto
  vengono nominati con il motivo ("Not conflicting: ag_S_0 (S and E both on my left)", al massimo 3 nomi, più il
  conteggio), e quelli del mio stesso braccio con "lane order". Ogni claim in conflitto porta la relazione:
  "(S->E, ETA 2.5s; crosses: my right to my left)" oppure "merges: also exits to S". La funzione
  `path_relation` coincide con `movements_conflict` su tutte le coppie di movimenti (test).
- **Velocità per cedere il passo.** Quando la decisione è cedere, l'agente scrive il calcolo: "Yield speed:
  sqrt(2 x 2.5 x (31.40 - 1)) = 12.3 m/s stops me 1 m before the line; target = min(13.9, 12.3) = 12.3 m/s (now
  13.9 m/s)". Il valore coincide con la `target_speed` della decisione.
- **Raggruppamento delle precedenze.** Le claim in conflitto sono di tre tipi: chi passa prima di me, chi
  precede io, e chi dovrei precedere ma ha l'ultima claim mancante (perdita V2V). Per ogni tipo, la prima claim
  è scritta per intero, con movimento, relazione e valori confrontati. Le altre vanno su una riga per regola,
  per esempio "Also before me: ag_E_1 (ETA 1.5s), ag_E_2 (ETA 2.5s), all conflicting with my path: each is
  already committed to crossing", oppure "I also go before ag_W_9 (ETA 9.5s), conflicting with my path: it
  arrives more than 1s after me". La frase sulla perdita V2V è scritta una sola volta: "The latest claims of
  ag_E_0, ag_E_1 and 3 others are missing (V2V loss): I wait for fresh information before committing". La
  regola dell'emergenza non è mai raggruppata. Serve a tenere le risposte sotto i 1024 token di generazione
  (vedi "Lunghezza delle risposte").

`src/agents/policies/common.py`: quando c'è un veicolo davanti, il car following scrive sempre la formula
completa, "target = min(free, my desired speed)". Prima, nei due casi limite, scriveva solo una conclusione.

### Momenti e bilanciamento

`src/dataset/moments.py` assegna a ogni decisione un *momento*: la prima regola rara che il ragionamento
applica, riconosciuta dalle frasi esatte della policy (per esempio `ix_emergency_yield`, `ix_deadlock`,
`ix_cannot_stop`, `lm_refused`, `cv_cut_in`), oppure `routine`. Un test controlla che ogni frase sia davvero scritta
da una policy, così una riformulazione non fa diventare `routine` un momento in silenzio.

`src/dataset/build.py`: il bilanciamento del train (`configs/dataset.yaml`, `by_moment: true`) lavora per
(scenario, manovra, momento), sempre con tetto 3000. Il momento è salvato in `meta.moment` di ogni riga. Val e
test non sono bilanciati e restano invariati.

### Le 12 000 decisioni del v4

`src/training/data.py`, `stratified_subsample`: prima prende fino a `moment_quota` (250) righe per ogni momento
non `routine` di ogni scenario, poi riempie fino a 12 000 rispettando le quote per scenario di v2/v3 (3900 lane
merge, 5867 incrocio, 2233 convoglio). Nessun episodio dà più del 25 % della quota di un momento, cioè 62 righe
(`moment_episode_share`): un momento visto quasi solo in un episodio darebbe altrimenti quasi-duplicati di
un'unica situazione, cioè passi consecutivi degli stessi veicoli. Il sorteggio è riproducibile (seed 42). Si
attiva da `configs/training_phi3_v4.yaml` (`moment_quota`, `scenario_shares`, `moment_episode_share`).

## Verifiche

`scripts/validate_reasoning.py` (esito in `validation.md` e `validation.json`) ricalcola tutto in modo
indipendente dal testo generato. Esito: **0 errori**.

1. **Stesse decisioni.** Sono stati confrontati tutti i 552 030 record del raw 1.7.0 e del raw 1.8.0. Cambia
   solo il testo dei passi di ragionamento, in 190 238 record. Tutti gli altri campi sono identici, compresi
   percezione, manovra, velocità obiettivo, messaggi V2V e metadati degli episodi.
2. **Testi ricalcolati.** Ogni affermazione nuova del testo è stata ricalcolata con `movements_conflict`,
   `side_map` e le formule. I controlli coprono:
   - 40 857 mappe dei lati del percorso;
   - 56 981 claim dichiarate "non in conflitto";
   - 65 938 claim in conflitto scritte per intero, controllando conflitto, movimento e relazione;
   - 61 217 claim nelle righe raggruppate, ciascuna in conflitto con il mio percorso;
   - 11 716 calcoli della velocità per cedere, di cui 11 687 coincidono con la `target_speed` di una decisione
     `yield`;
   - 149 138 formule del car following.
3. **Dataset derivati invariati.** Ricostruiti dal raw 1.8.0, `data/qa`, `data/qa2`, `data/qa3` e il benchmark di
   dominio (`data/benchmarks/domain`) sono identici byte per byte a quelli attuali: il question answering usa
   solo percezione e decisioni, non il testo del ragionamento.
4. **Split.** Val (37 229 righe) e test (32 663) hanno lo stesso numero di righe della 1.7.0 e gli stessi
   episodi. Il train bilanciato passa da 36 830 a 66 628 righe, perché il bilanciamento per momento tiene i
   momenti rari invece di scartarli. Le 221 942 righe prima del bilanciamento non cambiano.

### Le 12 000 decisioni: v3 contro v4

v3: estrazione casuale dalla 1.7.0 (momenti riconosciuti sul testo 1.7.0 con le stesse frasi). v4: estrazione
stratificata dalla 1.8.0, con quota 250 per momento e al massimo il 25 % della quota da un solo episodio. Il
mix di scenari è identico: 3900 lane merge, 5867 incrocio, 2233 convoglio.

| momento | v3 | v4 |
|---|---:|---:|
| incrocio: cedere al mezzo di soccorso | 28 | 187 |
| incrocio: il mezzo di soccorso decide (ego) | 10 | 129 |
| incrocio: stallo risolto | 10 | 122 |
| incrocio: impegnato, non più in grado di fermarsi | 20 | 203 |
| incrocio: claim mancante (perdita V2V) | 92 | 250 |
| incrocio: frenata d'emergenza | 3 | 23 |
| incrocio: veicoli senza V2V | 210 | 282 |
| incrocio: attesa lunga (anti-starvation, attesa più lunga) | 312 | 373 |
| incrocio: impegno a passare | 50 | 250 |
| lane merge: richiesta rifiutata / senza risposta / declinata | 10 / 8 / 0 | 88 / 117 / 22 |
| lane merge: richiesta di spazio | 20 | 250 |
| convoglio: inserimento (cut-in) / rallentamento brusco | 30 / 30 | 135 / 83 |
| convoglio: dati V2V persi / ingresso nel convoglio | 25 / 41 | 261 / 173 |
| decisioni di routine (tutti gli scenari) | 7398 | 4860 |

I momenti rari con meno di 250 righe sono presi tutti, e la quota resta il limite superiore. La cessione al
mezzo di soccorso compare in soli 7 episodi del train, 235 righe su 360 in uno solo (seed 2087): il tetto per
episodio la porta da 250 righe (64 % da quell'episodio) a 187, prese da episodi più vari.

### Lunghezza delle risposte

A runtime il modello genera al massimo 1024 token in un contesto di 4096: una risposta più lunga viene troncata,
risulta invalida e al suo posto si esegue l'azione dell'esperto. Il caso limite verrebbe così nascosto dietro la
guida dell'esperto. La tabella conta le risposte oltre 1024 token con un prompt che entra nel contesto (al
massimo 3072 token), cioè quelle che a runtime verrebbero troncate.

| | v3 (12 000 dalla 1.7.0) | v4 (12 000 dalla 1.8.0) |
|---|---:|---:|
| risposte oltre 1024 token | 46 | 16 |
| conversazioni oltre 4096 token (scartate in addestramento) | 16 | 3 |
| token della risposta, mediana / 95° percentile / massimo | 386 / 633 / 1409 | 445 / 799 / 1284 |
| troncabili, cedere al mezzo di soccorso | 5/28 (17,9 %) | 5/187 (2,7 %) |
| troncabili, stallo risolto | 2/10 (20 %) | 1/122 (0,8 %) |
| troncabili, claim mancante | 5/92 (5,4 %) | 4/250 (1,6 %) |
| troncabili, mezzo di soccorso ego | 1/10 (10 %) | 0/129 |

La prima bozza della 1.8.0, che scriveva per intero ogni claim in conflitto, aveva 786 risposte oltre i 1024
token. Le bozze successive le hanno ridotte a 250 e poi a 182. Raggruppando le righe per regola (una riga
completa per tipo) e scrivendo una sola volta la frase sulla perdita V2V si scende a 34, e a 16 con il tetto per
episodio, che toglie le ripetizioni dell'episodio più congestionato (seed 2087). Il raggruppamento
sposta 66 righe del train da `ix_arrive_together` a `ix_waiting`, perché la frase raggruppata della regola
anti-starvation contiene "been waiting for at least"; nessun momento raro cambia.

## Risultati del v4 (benchmark)

Il v4 (`models/phi3_cot_v4_round_00`) è stato addestrato sulla workstation; il quadro completo è in
[phi3_v4.md](../../../docs/addestramento/phi3_v4.md). Benchmark di dominio (`reports/benchmark/phi3_cot_v4`,
McNemar contro il v3 in `compare_phi3_cot_v3.json`):

| domande | v3 | v4 | p (McNemar) |
|---|---:|---:|---:|
| tutte (1346) | 0,765 | 0,829 | < 0,001 |
| S2 | 0,220 | 0,900 | < 0,001 |
| T5 | 0,527 | 0,667 | 0,031 |
| S4 | 0,660 | 0,707 | 0,42 |
| T3 | 0,840 | 0,673 | 0,002 |
| T4 | 0,687 | 0,613 | 0,14 |
| tipi addestrati (S1, S3, T1, T2) | 0,990 | 0,977 | 0,008 |

Nel v4 S2 e T5 non sono più tipi esclusi: P9 e P11 ne insegnano il procedimento. Il calo di T3 viene dalle righe P10/P11
di qa3, non dai dati di guida 1.8.0: lo prova una sonda causale (`reports/benchmark/phi3_cot_v4/analisi_T3_T4.md`).

Benchmark delle azioni (600 scene, analisi in `reports/benchmark/phi3_cot_v4/analisi_azioni.md`): manovra
0,805 → 0,837, accordo completo 0,773 → 0,805; manovra all'incrocio 0,680 → 0,721, nella fusione
0,860 → 0,902; nel convoglio l'accordo completo scende da 0,947 a 0,867. Nessuno dei test appaiati resiste alla
correzione di Holm.

La valutazione in closed loop è ancora in corso: i suoi risultati e il confronto con i criteri di successo non
sono ancora disponibili.

## Limiti e confondimento

- **v3 -> v4 non è scomponibile.** Il v4 cambia insieme le decisioni (1.8.0) e il question answering (qa3). Con
  un solo addestramento prima del code freeze, la differenza tra v3 e v4 non si può attribuire all'una o
  all'altra parte. È dichiarato nell'intestazione di `configs/training_phi3_v4.yaml`.
- **Solo dati dell'esperto, niente DAgger.** Gli stati che il modello visita in closed loop restano sotto-coperti
  (spostamento di distribuzione). I seed 20000-20004 restano puliti per la valutazione.
- **La decelerazione di comfort non è nel prompt.** Il prompt mostra lo stile di guida (prudente 2,0, normale
  2,5, deciso 3,0 m/s²), ma ogni agente ha uno scarto casuale del ±10 %. La velocità per cedere si ricava quindi
  solo in modo approssimato. Aggiungere il valore avrebbe cambiato i prompt di qa3 e del benchmark, che
  devono restare identici.
- **Durata degli episodi.** Il train usa episodi da 120 s, il closed loop da 180 s. Il 20,7 % delle decisioni
  del r0 cade dopo i 120 s e il 10 % dopo attese di 30 s o più (0,1 % nel train).
- **Lo shield di sicurezza è quasi inerte.** Considera `yield` e `stop` come frenate qualunque sia la velocità
  obiettivo, quindi non vede né "cedo il passo a velocità costante" né "mi fermo dentro lo spazio di arresto".
  Non è stato modificato: il miglioramento deve venire dal modello, e cambiare lo shield renderebbe
  incomparabili le valutazioni già fatte.
- **Episodi registrati prima di `adopt`.** Gli episodi del r0 (incrocio e fusione) e il seed 20000 del v3 sono
  stati prodotti con l'harness precedente: non sono confrontabili con quelli nuovi, e il replay con il codice
  attuale non li riproduce identici (`compare` riporta `identical: false`); vanno rigiocati con il codice con cui
  sono stati registrati.
- **I veicoli raggruppati non hanno il motivo geometrico.** Nelle righe raggruppate (61 217 claim nel raw) i
  veicoli sono dati come "conflicting with my path" senza dire quale lato attraversano. La geometria si impara
  dalla mappa dei lati, dalla lista "Not conflicting" e dalla prima riga completa di ogni tipo. Gli script
  di diagnosi del closed loop, che contano le righe nel formato completo, vanno estesi alle righe raggruppate
  prima di confrontare v4 con r0 e v3, altrimenti la quota di citazioni non in conflitto cala solo per il
  formato.
- **Contesto di 4096 token.** Al benchmark d'azione 42 prompt dell'incrocio non entrano nel contesto con 1024
  token di risposta (parse rate all'incrocio 0,83, 0,98 sui prompt che entrano). Il limite è lo stesso per v3 e v4.
