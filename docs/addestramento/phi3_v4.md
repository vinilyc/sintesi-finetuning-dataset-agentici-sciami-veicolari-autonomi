# Phi-3-mini v4: guidare meglio all'incrocio e nei casi limite

> Obiettivo O5 della proposta. Codice: `src/agents/policies/intersection.py` e `common.py` (testo del
> ragionamento), `src/dataset/moments.py` (momenti), `src/dataset/build.py` (bilanciamento per momento),
> `src/training/data.py` (`stratified_subsample`), `src/dataset/qa.py` (P8-P11), `src/agents/base.py` e
> `src/training/controller.py` (`adopt`), `configs/training_phi3_v4.yaml`.
> Dati: dataset 1.8.0 (`data/processed`) e domande 3.0.0 (`data/qa3`, stage DVC `qa3`).
> Report: `reports/quality/dataset_1_8`, `reports/quality/qa3`, `reports/benchmark/phi3_cot_v4`.
> Il v3 è descritto in [phi3_v3.md](phi3_v3.md), il benchmark in [benchmark.md](benchmark.md).

## 1. Perché un v4

### 1.1 Il v3 sul benchmark

Il v3 migliora il v2 sul benchmark di dominio: 0,765 contro 0,717 (McNemar p = 0,0001). Sui tipi esclusi salgono
S4 (0,473 → 0,660) e T3 (0,653 → 0,840). Due tipi restano al livello del caso.

- **S2** (da che lato arriva un veicolo): 0,22. Il v3 risponde con il braccio del veicolo (la primitiva P2) e non
  applica la rotazione. Ha imparato "il mio braccio → il braccio alla mia destra" (P1), mai l'inverso
  "braccio → lato".
- **T5** (entrerò nell'incrocio entro 3 s?): 0,527. Il v3 riformula la domanda come "riesco ad attraversare entro
  3 s", calcola un tempo invece della strada percorsa in 3 s e risponde "sì" 109 volte su 149. In più 104 delle 150
  risposte non sono determinate dai campi del prompt: dipendono da ciò che faranno gli altri veicoli.

### 1.2 Il v3 e il round 0 in closed loop

All'incrocio il round 0 è stato valutato su 5 episodi (seed 20000-20004), il v3 solo sul seed 20000, l'unico
episodio confrontabile tra i due (`reports/quality/dataset_1_8/README.md`).

| seed 20000 | r0 (dataset 1.6.0) | v3 (dataset 1.7.0 + qa2) |
|---|---|---|
| accordo con l'esperto sulla manovra | 0,735 | 0,871 |
| collisioni | 0 | 0 |
| teletrasporti (stallo di 60 s) | 3 | 1 |
| agenti non arrivati a t = 180 s | 2 | 0 |
| tempo perso totale | 1533,8 s | 325,1 s |
| righe di priorità su veicoli il cui percorso non incrocia il mio | 48% (su 5 episodi) | 641/1097 (58%) |
| frenate dell'esperto a rischio alto o critico non seguite | 11/77 | 52/99 |
| "yield" del modello con velocità obiettivo pari a quella attuale | | 216/308 |

Il v3 ha risolto gran parte dei problemi di coda e di stallo del round 0. Restano due difetti, che sono il
meccanismo delle due collisioni del round 0 (seed 20001 e 20002).

1. **Precedenza a veicoli che non sono in conflitto.** Il testo dell'esperto elencava solo i veicoli in conflitto
   e non diceva mai *perché* lo sono: la geometria dei percorsi restava implicita.
2. **Cedere il passo senza rallentare.** In entrambe le collisioni il veicolo che doveva cedere ha scelto `yield`
   tenendo come obiettivo la velocità attuale (12,78 e 14,58 m/s). L'esperto invece scendeva alla velocità che lo
   ferma prima della linea, ma il suo testo non mostrava quel calcolo.

**I casi rari mancavano.** Il bilanciamento del train per (scenario, manovra), con tetto 3000, scartava i momenti
rari, e l'estrazione casuale delle 12.000 decisioni ne teneva circa un terzo. Nel sottoinsieme del v3 ci sono 28
cessioni al mezzo di soccorso, 10 stalli risolti e 20 casi di "impegnato e non più in grado di fermarsi".

### 1.3 Un difetto del simulatore: lo stato ombra dell'esperto

In closed loop l'esperto ragiona su ogni stato per produrre l'etichetta, poi si esegue l'azione del modello.
`retract()` toglieva i messaggi dell'esperto ma non lo stato che il suo ragionamento aveva modificato. Nel round 0,
62 dei 63 impegni a passare erano dell'esperto mentre il modello si fermava o cedeva; nel v3 sul seed 20000 erano
12 su 12. Quello stato compariva nel prompt successivo (`committed=True`) e il modello lo copiava nelle sue claim
V2V. La correzione è descritta al §7.

## 2. Dataset 1.8.0: stesse decisioni, ragionamento riscritto

Le decisioni degli esperti restano identiche alla 1.7.0. Cambiano il testo del ragionamento, il bilanciamento del
train e la scelta delle 12.000 decisioni del fine-tuning.

### 2.1 Il testo del ragionamento

`src/agents/policies/intersection.py`:
- **Geometria del percorso.** Prima delle claim, l'agente scrive i lati del proprio percorso, per esempio
  `My path N->S: left exit N, arm E, entry S; right arm W`. I veicoli non in conflitto sono nominati con il motivo
  (`Not conflicting: ag_S_0 (S and E both on my left)`, al massimo 3 nomi più il conteggio). Ogni claim in
  conflitto porta la relazione: `(S->E, ETA 2.5s; crosses: my right to my left)` oppure `merges: also exits to S`.
- **Velocità per cedere il passo.** Quando la decisione è cedere, il testo mostra il calcolo:
  `Yield speed: sqrt(2 x 2.5 x (31.40 - 1)) = 12.3 m/s stops me 1 m before the line; target = min(13.9, 12.3) = 12.3 m/s`.
  Il valore coincide con la `target_speed` della decisione.
- **Raggruppamento delle precedenze.** Per ogni tipo di claim in conflitto (chi passa prima di me, chi precedo io,
  chi ha l'ultima claim mancante) la prima è scritta per intero; le altre vanno su una riga per regola
  (`Also before me: ag_E_1 (ETA 1.5s), ag_E_2 (ETA 2.5s), all conflicting with my path: ...`). La frase sulla
  perdita V2V è scritta una volta sola. La regola dell'emergenza non è mai raggruppata.

`src/agents/policies/common.py`: con un veicolo davanti, il car following scrive sempre la formula completa
`target = min(free, my desired speed)`.

| Prima (1.7.0) | Ora (1.8.0) |
|---|---|
| solo le claim in conflitto, senza motivo | lati del mio percorso, `Not conflicting: ... (motivo)`, relazione su ogni claim in conflitto |
| `yield` con la velocità obiettivo senza calcolo | `Yield speed: sqrt(2 x a x (d - 1)) = ...; target = min(...)` |
| ogni claim in conflitto su una riga propria | una riga completa per tipo, le altre raggruppate per regola |
| car following: nei due casi limite solo la conclusione | sempre `target = min(free, my desired speed)` |

### 2.2 Momenti e bilanciamento

`src/dataset/moments.py` assegna a ogni decisione un **momento**: la prima regola rara che il ragionamento applica,
riconosciuta dalle frasi esatte della policy (per esempio `ix_emergency_yield`, `ix_deadlock`, `ix_cannot_stop`,
`lm_refused`, `cv_cut_in`, `cv_v2v_lost`), oppure `routine`. Le regole sono ordinate dalla più rara e critica alla
più comune. Un test (`tests/test_moments.py`) controlla che ogni frase sia davvero scritta da una policy, così una
riformulazione non trasforma un momento in `routine` senza che nessuno se ne accorga.

Il momento è salvato in `meta.moment`. Il bilanciamento del train (`configs/dataset.yaml`, `by_moment: true`)
lavora per (scenario, manovra, momento), sempre con tetto 3000. Il train bilanciato passa da 36.830 a 66.628
righe, perché i momenti rari non vengono più scartati. Val (37.229 righe) e test (32.663) non sono bilanciati e
restano invariati.

### 2.3 Verifiche

`scripts/validate_reasoning.py` ricalcola tutto in modo indipendente dal testo generato. Esito: **0 errori**.
- **Stesse decisioni.** Tutti i 552.030 record grezzi della 1.7.0 e della 1.8.0 sono stati confrontati. Cambia solo
  il testo dei passi di ragionamento, in 190.238 record; percezione, manovra, velocità obiettivo, messaggi e
  metadati sono identici.
- **Testi ricalcolati** con `movements_conflict`, `side_map` e le formule: 40.857 mappe dei lati, 56.981 claim
  "non in conflitto", 65.938 claim in conflitto scritte per intero, 61.217 claim nelle righe raggruppate, 11.716
  velocità per cedere (11.687 coincidono con la `target_speed` di una decisione `yield`), 149.138 formule del car
  following.
- **Dataset derivati invariati.** Ricostruiti dalla 1.8.0, `data/qa`, `data/qa2`, `data/qa3` e il benchmark di
  dominio sono identici byte per byte: le domande usano solo percezione e decisioni, non il testo.

## 3. Domande 3.0.0 (qa3): S2 e T5

`data/qa3` contiene le 9.065 righe di qa2 invariate byte per byte, più quattro primitive nuove e le coppie di
contrasto, solo sugli episodi di train e val (`reports/quality/qa3`).

| Primitiva | Domanda | Procedura insegnata | Serve a |
|---|---|---|---|
| P8 | il braccio X è alla mia destra, sinistra o di fronte? | braccio → lato, l'inverso di P1 | S2 |
| P9 | da che lato arriva il veicolo V? | il mio braccio da `Context: origin=`, il suo dal campo `origin` del messaggio V2V, poi la rotazione | S2 |
| P10 | raggiungo la fine della corsia entro H s? | strada in H s con l'accelerazione attuale, fermandosi a velocità zero, confrontata con la distanza | T5 |
| P11 | entrerò davvero nell'incrocio entro H s? | cinematica e protocollo (impegno, coda, precedenza, distanza di arresto), solo dove il prompt lo determina | T5 |
| P2-ct, P10-ct | la stessa scena di una P9 o di una P11 | "da quale braccio" contro "da quale lato"; "raggiungo" contro "entro" | S2, T5 |

- **Quantità** (train): 240 P8, 480 P9, 480 P10 con orizzonte H da 2 a 5 s, 480 P11 (240 sì e 240 no), 313 coppie
  di contrasto. In tutto 11.058 righe di train, contro 9.065 di qa2.
- **Contro le scorciatoie.** In un terzo delle scene P9 l'id del veicolo non nomina il braccio, le formulazioni
  sono 4 o 5 per tipo (somiglianza di Jaccard con S2 e T5 al massimo 0,40) e le opzioni sono in ordine casuale.
- **Verifica.** `scripts/validate_qa.py` ricalcola ogni etichetta dal testo del prompt, senza usare il codice che
  l'ha generata: 0 errori di formato e 0 errori di ricalcolo.

**S2 e T5 non sono più tipi esclusi.** P9 e P11 insegnano la loro procedura su altre scene e formulazioni. Nel v4
i punteggi di S2 e T5 misurano una procedura addestrata, applicata a episodi mai visti. Il trasferimento resta
misurato da S4, T3 e T4. Il gruppo `training:held_out` del benchmark continua invece a contare S2 e T5 tra gli
esclusi, quindi il v4 va letto per tipo.

## 4. Dati e addestramento

### 4.1 Le 12.000 decisioni

`stratified_subsample` (`src/training/data.py`) sceglie le decisioni in due passi.
1. Per ogni momento non `routine` di ogni scenario prende fino a `moment_quota` = **250** righe, a caso. Nessun
   episodio ne dà più del 25% (`moment_episode_share`), cioè 62 righe: un momento visto quasi solo in un episodio
   darebbe altrimenti passi consecutivi degli stessi veicoli. Un momento con meno di 250 righe è preso tutto.
2. Riempie fino a 12.000 con righe a caso, rispettando il mix di scenari di v2 e v3 (`scenario_shares`): 3.900
   lane merge, 5.867 incrocio, 2.233 convoglio.

Il sorteggio è riproducibile (seme 42).

| momento | v3 | v4 |
|---|---:|---:|
| incrocio: cedere al mezzo di soccorso | 28 | 187 |
| incrocio: il mezzo di soccorso decide (ego) | 10 | 129 |
| incrocio: stallo risolto | 10 | 122 |
| incrocio: impegnato, non più in grado di fermarsi | 20 | 203 |
| incrocio: claim mancante (perdita V2V) | 92 | 250 |
| incrocio: frenata d'emergenza | 3 | 23 |
| incrocio: impegno a passare | 50 | 250 |
| lane merge: richiesta rifiutata / senza risposta / declinata | 10 / 8 / 0 | 88 / 117 / 22 |
| lane merge: richiesta di spazio | 20 | 250 |
| convoglio: inserimento (cut-in) / rallentamento brusco | 30 / 30 | 135 / 83 |
| convoglio: dati V2V persi / ingresso nel convoglio | 25 / 41 | 261 / 173 |
| decisioni di routine (tutti gli scenari) | 7.398 | 4.860 |

La cessione al mezzo di soccorso compare in soli 7 episodi del train, 235 righe su 360 in uno solo: il tetto per
episodio la porta da 250 righe (64% da quell'episodio) a 187, da episodi più vari.

**Lunghezza delle risposte.** A runtime il modello genera al massimo 1.024 token: una risposta più lunga viene
troncata, è invalida e al suo posto si esegue l'azione dell'esperto, che nasconderebbe proprio il caso limite.
Nel sottoinsieme del v4 le risposte oltre 1.024 token sono 16 (v3: 46) e le conversazioni oltre 4.096 token 3
(v3: 16). Per la cessione al mezzo di soccorso le risposte troncabili scendono da 5/28 a 5/187. La prima bozza
della 1.8.0, con ogni claim scritta per intero, ne aveva 786: è il motivo del raggruppamento del §2.1.

### 4.2 Impostazioni

`configs/training_phi3_v4.yaml`:
- 12.000 decisioni (1.8.0) più tutte le 11.058 domande di qa3. Le 3 conversazioni oltre 4.096 token sono
  scartate: restano 23.055 esempi, 1.441 step;
- stesse impostazioni di v2 e v3: LoRA r16, α32, dropout 0,05 su tutte le matrici lineari, base bf16, learning
  rate 2·10⁻⁴, batch effettivo 16, warmup 3%, 1 epoca, contesto 4.096 token;
- output in `models/phi3_cot_v4_round_00`, circa 12 ore e mezza sulla GPU condivisa.

**Confondimento dichiarato.** Dal v3 al v4 cambiano insieme i dati di guida (1.8.0 e la scelta per momento) e le
domande (qa3). Con un solo addestramento prima del code freeze la differenza non si può attribuire all'una o
all'altra parte; è scritto nell'intestazione della configurazione.

## 5. Risultati sui benchmark

### 5.1 Benchmark di dominio

1.346 domande, McNemar esatto v4 contro v3 (`compare_phi3_cot_v3.json`).

| Gruppo | v3 | v4 | solo v3 | solo v4 | p |
|---|---:|---:|---:|---:|---:|
| tutte | 0,765 | **0,829** | 138 | 224 | < 0,0001 |
| spaziali | 0,716 | **0,891** | 31 | 136 | < 0,0001 |
| temporali | 0,805 | 0,779 | 107 | 88 | 0,197 |
| S1 | 0,993 | 0,987 | 1 | 0 | 1,0 |
| S2 (procedura addestrata nel v4) | 0,220 | **0,900** | 3 | 105 | < 0,0001 |
| S3 | 0,993 | 0,973 | 3 | 0 | 0,25 |
| S4 (escluso) | 0,660 | 0,707 | 24 | 31 | 0,419 |
| T1 | 0,987 | 0,967 | 3 | 0 | 0,25 |
| T2 | 0,986 | 0,980 | 1 | 0 | 1,0 |
| T3 (escluso) | **0,840** | 0,673 | 42 | 17 | 0,0015 |
| T4 (escluso) | 0,687 | 0,613 | 28 | 17 | 0,135 |
| T5 (procedura addestrata nel v4) | 0,527 | **0,667** | 33 | 54 | 0,031 |
| S1, S3, T1, T2 | 0,990 | 0,977 | 8 | 0 | 0,008 |
| lane merge | **0,917** | 0,870 | 32 | 16 | 0,029 |
| incrocio | 0,679 | **0,807** | 89 | 183 | < 0,0001 |
| convoglio | 0,808 | 0,837 | 17 | 25 | 0,280 |

Le risposte leggibili salgono da 0,958 a 0,984 e quelle con la struttura percezione-ragionamento-azione da 0,973
a 0,992.

Come leggerli:
- S2 e T5 salgono, ma sono tipi di cui il v4 ha visto la procedura. Per S2 c'è un indizio del benchmark: in tutte
  le 150 domande l'id del veicolo contiene il braccio. Va controllato nel ragionamento che il braccio venga dal
  campo `origin`. T5 va letto separatamente sulle 46 domande che i campi del prompt determinano e sulle 104
  indeterminate (`reports/quality/qa3/t5.md`): **da fare**.
- Sul trasferimento ai tipi davvero esclusi il quadro è misto: S4 sale senza significatività, T3 scende in modo
  significativo, T4 scende senza significatività (§6.1).
- Sui tipi addestrati il v4 perde 8 domande e non ne guadagna nessuna. Delle 8, 3 erano vittorie del v3 con un
  ragionamento rotto: i peggioramenti netti sono 5, con errori a monte (disuguaglianze false, campi inventati),
  non con il meccanismo di T3.
- Il calo su lane merge (32 contro 16) viene in parte da T4, dove le domande perse sono concentrate in lane merge
  (13 perse, 1 guadagnata).

### 5.2 Benchmark delle azioni

600 scene fisse di test, uguali per tutti i modelli; 42 prompt dell'incrocio non entrano nel contesto con 1.024
token di risposta, per v3 e per v4. McNemar esatti da `analisi_azioni.md`, con una risposta nulla contata come
sbagliata.

| | v3 | v4 | solo v3 | solo v4 | p |
|---|---:|---:|---:|---:|---:|
| manovra | 0,805 | **0,837** | 14 | 33 | 0,008 |
| accuratezza bilanciata | 0,770 | 0,799 | | | |
| accordo completo (manovra, velocità, messaggi) | 0,773 | **0,805** | 23 | 42 | 0,025 |
| messaggi | 0,910 | 0,910 | | | |
| MAE della velocità obiettivo | 0,162 m/s | 0,179 m/s | | | |
| lane merge, manovra | 0,860 | **0,902** | 4 | 13 | 0,049 |
| incrocio, manovra | 0,680 | 0,721 | | | |
| convoglio, manovra | 1,000 | 0,991 | | | |
| convoglio, accordo completo | **0,947** | 0,867 | 11 | 2 | 0,022 |
| incrocio, yield riconosciuti | 15/20 | 10/20 | 5 | 0 | 0,0625 |

Nessuno degli 8 test resiste alla correzione di Holm, e le scene sono raggruppate per episodio, quindi i p sono
ottimistici. La direzione però è chiara: il v4 sceglie la manovra giusta più spesso, soprattutto in lane merge,
e nel convoglio perde accordo sulla velocità.

I momenti rari che il bilanciamento ha moltiplicato ora vengono riconosciuti, ma scattano anche dove non
dovrebbero.

| Momento | positivi dell'esperto | v3 TP/FP/FN | v4 TP/FP/FN |
|---|---:|---|---|
| convoglio, V2V perso | 3 | 0/0/3 | 3/11/0 |
| incrocio, claim mancante | 17 | 0/0/17 | 6/12/11 |
| fusione, promessa di precedenza | 4 | 0/0/4 | 4/0/0 |

## 6. Le due regressioni

Le due regressioni analizzate per intero sono T3 nel benchmark di dominio e il ripiego ACC nel convoglio. C'è un
solo addestramento per ricetta e dati di guida e domande cambiano insieme, quindi le attribuzioni sono prove
lessicali e di esposizione. Fa eccezione T3, la cui causa è provata da una sonda separata (fine del §6.1).

### 6.1 T3: la procedura di P10/P11 applicata ai tempi

P10 e P11 concludono con frasi come "Distance in H s = v × H … X m >= Y m: I get there": lì il valore più grande
vince. Il v4 trasferisce lo schema sui tempi di T3, dove il valore più grande significa arrivare dopo. Esempio
(T3-084, risposta corretta: l'altro): "8.2 s >= 5.01 s: I reach first", risposta "me".
- Le risposte T3 del v4 con `>=` sono 47, con accuratezza 0,40; senza `>=` sono 103, con accuratezza 0,80.
- Nei casi con il proprio tempo a sinistra di `>=` e l'ETA dell'altro a destra, il v3 conclude "l'altro" 8 volte
  su 8 (giusto), il v4 "io" 8 volte su 8 (sbagliato).
- "Distance in" passa da 0 a 19 risposte, "I reach" da 0 a 57. Le frasi non compaiono in qa2 né nei dati di guida
  addestrati; qa3 ne ha centinaia di righe. I dati di guida non c'entrano per questo errore: nessuna riga, né
  1.7.0 né 1.8.0, confronta due tempi in secondi.
- Gli altri errori sui 42 item persi: decisioni che contraddicono il confronto appena scritto (12), riformulazioni
  distanza-raggiungimento con prodotti senza senso (12), differenze lette con il segno sbagliato (6), ETA
  ricalcolate invece di lette (6), risposte "tie" (4). In circa 15 dei 42 ci sono numeri derivati sbagliati.
- Una parte dello 0,84 del v3 era una scorciatoia: ha risposto bene a tutti i 52 item con risposta "io" in cui non
  scriveva nessun confronto. Il v4 calcola sempre: guadagna dove arriva prima l'altro (16 dei 17 item
  guadagnati) e perde dove il calcolo va storto. Le inversioni sui casi "io" (da 2 a 18 errori) dall'analisi
  lessicale non si attribuiscono; la sonda qui sotto mostra che le righe P10/P11 bastano a produrle.

T4 non peggiora in modo significativo (28 contro 17, p = 0,135). Mostra però lo stesso fenomeno: il v4 sostituisce
spesso il criterio di T4 con quello di T1, un tipo addestrato, e confronta il distacco tra 3 s con il distacco di
sicurezza invece che con quello attuale.

**Prova causale: la sonda.** I checkpoint intermedi del v4 non esistono (l'addestramento conserva solo gli ultimi
2), quindi la verifica è un esperimento separato. Due rami continuano l'adapter del v3 per un'epoca, con le
impostazioni del v3 e lo stesso numero di passi (140):
- **sonda:** le 1.115 righe P10/P11 di qa3 più 1.115 righe del mix del v3;
- **controllo:** 2.230 righe del mix del v3.

Risultati sulle stesse 600 domande (T1, T3, T4, T5) per i quattro modelli:

| Tipo | v3 | controllo | sonda | v4 |
|---|---:|---:|---:|---:|
| T1 | 0,987 | 0,973 | 0,973 | 0,967 |
| T3 | 0,840 | **0,867** | **0,380** | 0,673 |
| T4 | 0,687 | 0,680 | 0,673 | 0,613 |
| T5 | 0,527 | 0,560 | 0,647 | 0,667 |

- **T3 scende solo nella sonda:** rispetto al controllo perde 80 domande e ne guadagna 7 (McNemar, p < 10⁻¹⁵). Il
  controllo resta al livello del v3 (14 contro 18, p = 0,60), quindi non è una deriva dell'addestramento.
- **Il meccanismo è lo stesso del v4, più marcato:** "Distance in" compare in 125 risposte T3 su 150 (v4: 19,
  controllo: 0), e le risposte con `>=` hanno accuratezza 0,23. Nella sonda P10/P11 sono metà delle righe; nel v4
  circa il 5% (1.115 su 23.055).
- **Anche le inversioni sui casi "io" vengono da P10/P11:** 56 errori su 75 nella sonda, 11 nel controllo. Il
  ribilanciamento della 1.8.0 non è nella sonda e resta una possibile concausa.
- **T4 non dipende da P10/P11:** sonda e controllo sono pari (17 contro 16, p = 1).
- **T5 sale anche nella sonda** (0,560 → 0,647), ma da solo non è significativo (p = 0,17).

È un solo run per ramo, e la dose di P10/P11 è più alta che nel v4: la sonda prova che quelle righe bastano a
causare l'errore, non quanto pesino nel calo del v4. La correzione sarebbe nei dati, non ancora addestrata. La
conclusione di P10/P11 dovrebbe dire che cosa confronta ("distanza percorsa 40 m, distanza dalla linea 25 m: la
copro") invece del solo `X >= Y: I get there`; servirebbero anche righe di contrasto sui tempi, dove vince il
valore più piccolo. Le righe di guida non confrontano mai due tempi in secondi, quindi l'effetto sulle decisioni
in closed loop dovrebbe essere limitato. Dettagli e riproduzione: `reports/benchmark/phi3_cot_v4/analisi_T3_T4.md`
e `scripts/build_t3_probe.py`.

### 6.2 Convoglio: il v4 inventa la perdita del V2V

L'esperto passa all'ACC con i soli sensori (tempo di distanziamento 1,2 s invece di 0,6 s) solo se non ha un
messaggio del predecessore vecchio al massimo 1,0 s (`STATE_TTL` in `src/agents/policies/convoy.py`). In 11 scene
il v4 scrive "No fresh V2V data from <predecessore>: falling back to sensor-only ACC" quando il predecessore è
fresco. La manovra resta `follow`, ma la distanza desiderata raddoppia e la velocità obiettivo scende di 3,6-5,2 m/s.
Nelle 3 scene in cui il V2V manca davvero, il v4 fa il ripiego in tutte e 3, il v3 in nessuna.

- **Esposizione.** Le righe di ripiego nel sottoinsieme passano da 25 su 2.233 righe di convoglio (1,1%) a 261 su
  2.233 (11,7%). L'aumento viene dal bilanciamento per momento della 1.8.0, che tiene intero `cv_v2v_lost`; la
  quota di 250 non è la causa (senza quota sarebbero 318). Il testo del ripiego è identico nelle due versioni.
- **Una debolezza comune.** Né il prompt né il ragionamento dicono l'età del messaggio rispetto alla soglia di
  1,0 s. Vale per v3 e v4, quindi non spiega la differenza, ma rende la regola difficile da imparare.
- **Effetto atteso in closed loop.** In 9 degli 11 casi il v4 comanda tra −3,6 e −4,9 m/s². Lo shield non
  interviene sulle frenate eccessive. SUMO limita la frenata a 4,5 m/s², quindi più che collisioni ci si aspettano
  onde di frenata lungo il plotone. Lo dirà il closed loop del convoglio (§8).

Lo stesso schema si vede all'incrocio: il v4 dichiara claim mancanti dove non lo sono (12 falsi positivi) e in 4
casi risponde `stop` a 9-52 m dalla linea, dove l'esperto cede il passo (`yield` riconosciuti da 15/20 a 10/20;
4 dei 5 persi vengono dallo stesso episodio).
Tra le righe in cui un altro veicolo ha la precedenza, lo stop passa dal 33% (v3) al 59% (v4).

**Correzioni possibili** per una versione successiva: scrivere l'età del messaggio rispetto alla soglia
("received 0.5 s ago ≤ 1.0 s: fresh"), aggiungere esempi di contrasto vicini alla soglia, moderare il
bilanciamento per momento invece di tenere interi i momenti rari.

## 7. Correzione dell'harness del closed loop

Il difetto del §1.3 vale per ogni scenario: l'esperto ragiona come se i suoi messaggi fossero stati inviati.

- `VehicleAgent.adopt(action)` (`src/agents/base.py`, vuoto di default) è chiamato da `execute()` subito dopo
  `retract()` (`src/training/controller.py`). Allinea lo stato che dipende dalla decisione all'azione davvero
  eseguita.
- **Incrocio** (`IntersectionAgent.adopt`): ripristina l'impegno di prima del ragionamento e lo aggiorna con la
  claim del modello. Il veicolo risulta impegnato solo se il modello si è impegnato, o se lo era già e non ha
  annunciato altro. Le claim inviate sono ricostruite da quella del modello. L'incrocio risulta liberato
  (`cleared`) solo se il modello ha mandato il rilascio: altrimenti l'esperto lo etichetta di nuovo al passo
  successivo, invece di lasciare che gli altri veicoli vedano la claim solo scadere.
- **Lane merge** (`merge.py`): il beacon, le richieste a cui si è risposto e la promessa di cedere seguono i
  messaggi del modello. Senza correzione un modello muto non mandava più il beacon (il timer diceva che l'aveva
  appena fatto), lasciava richieste senza risposta per sempre e mostrava promesse mai fatte. Una promessa che
  l'esperto lascia cadere per percezione nello stesso passo (il veicolo si è già immesso) non viene ripristinata,
  e nemmeno una promessa già scaduta.
- **Convoglio** (`convoy.py`): l'avviso di cut-in, le richieste di ingresso a cui si è risposto e i membri del
  plotone seguono i messaggi del modello. Senza correzione il leader contava come membri veicoli che il modello
  non aveva mai accettato.
- `VehicleAgent.replies()` (`base.py`) ricava da un'azione le richieste a cui risponde.

Nella stessa revisione il controller è diventato più severo con i messaggi del modello (`parse_decision` in
`src/training/controller.py`); una risposta che non rispetta queste regole è invalida e si esegue l'azione
dell'esperto:
- una risposta a una richiesta deve essere indirizzata a chi l'ha mandata;
- il contenuto deve avere i campi che gli esperti riceventi leggono (`check_content`): velocità e posizione
  nello stato del plotone, la lista dei membri con il nuovo arrivato nell'accettazione di un ingresso, posizione e
  velocità numeriche nel beacon di immissione, valori numerici negli avvisi di pericolo. Prima un messaggio
  malformato faceva fallire il ricevente e terminava l'episodio.

Lo scudo di sicurezza non conta più come intervento una risposta con la stessa manovra dell'esperto: l'esperto
stesso, già impegnato, attraversa anche a rischio critico, e quelle risposte gonfiavano il tasso di interventi.

Le correzioni sono state verificate su tutti i 19 episodi di valutazione (nominali e casi limite dei tre scenari):
- eseguendo l'azione dell'esperto attraverso il controller, ogni episodio coincide con quello dell'esperto;
- con un modello che non manda messaggi, o che rifiuta ogni richiesta, nessuna violazione delle invarianti
  (stato coerente con i messaggi eseguiti);
- disattivando `adopt`, le stesse invarianti segnalano centinaia di violazioni, quindi il controllo è sensibile.

I test unitari sono in `tests/test_policies.py` (modello muto, rifiuto, accettazione, rilascio dell'incrocio,
`test_executing_the_expert_action_changes_nothing`) e in `tests/test_training.py` (contenuto dei messaggi,
destinatario delle risposte, scudo).

Conseguenza sulle tabelle: tutti gli episodi del round 0 e il seed 20000 del v3 sono stati prodotti prima della
correzione e vanno indicati come "harness precedente". I vecchi closed loop del round 0 in lane merge e nel
convoglio non sono confrontabili con quelli nuovi. I risultati dell'esperto non cambiano.

## 8. Valutazione in closed loop: in corso

La valutazione non è finita e non ci sono ancora risultati del v4 in closed loop.

1. **Incrocio, seed 20000-20004** (nominale, arrivo simultaneo, mezzo di soccorso, veicoli non connessi, traffico
   intenso): esperto, round 0, v4 e v3. Del v3 esiste finora solo il seed 20000, prodotto con l'harness
   precedente e non ripetuto; i seed 20001-20004 del v3 seguono quelli del v4.
2. **Convoglio, seed 20000-20005**: nominale e i 5 casi limite (frenata brusca del leader, cut-in, degrado V2V,
   richiesta di ingresso, calo del limite di velocità). Solo esperto e v4.
3. **Lane merge, seed 20000-20005**: nominale e i 5 casi limite (traffico denso, veicolo non cooperativo, perdita
   di comunicazioni, veicolo lento, corsia di accelerazione corta). Solo esperto e v4.
4. **Incrocio, casi limite aggiuntivi**: perdita di comunicazioni (seed 20005) e occlusione (seed 20006). Solo
   esperto e v4.

Un episodio per caso limite dà un risultato per caso, non una statistica.

**Criteri fissati prima dei risultati**, sui seed 20000-20004 dell'incrocio: nessuna collisione; meno compiti
falliti e meno teletrasporti del round 0; meno occorrenze dei tre errori mirati (precedenza a veicoli non in
conflitto, yield senza rallentare, frenate critiche non seguite); tempo perso non peggiore. Prima del confronto
gli script di diagnosi vanno estesi alle righe raggruppate della 1.8.0 ("Also before me:", "I also go before"),
altrimenti la quota di citazioni non in conflitto cala solo per il formato.

**Cautele di lettura.** Il v4 gira con l'harness corretto, il round 0 con quello precedente: sugli stessi seed
una differenza tra i due mescola il modello e la correzione. Il totale del v3 sui seed 20000-20004 mescolerà a sua
volta le due versioni dell'harness (il seed 20000 con la precedente, gli altri con quella corretta). Per lo stesso
motivo il numero di interventi dello scudo del round 0 non è confrontabile con quello del v4 (§7).

## 9. Limiti

- **v3 → v4 non è scomponibile** tra dati di guida e domande, e c'è un solo addestramento per ricetta. L'unica
  eccezione è il calo di T3, attribuito a P10/P11 dalla sonda (§6.1).
- **Trasferimento negativo fra template:** una procedura insegnata con un template (P10/P11, "il valore più grande
  vince") viene applicata a un tipo vicino con il verso opposto (T3). Con un modello piccolo, template diversi
  devono differire anche nella forma, non solo nei numeri.
- **Solo dati dell'esperto, niente DAgger:** gli stati che il modello visita in closed loop restano sotto-coperti.
  I seed 20000-20004 restano puliti per la valutazione.
- **Il bilanciamento per momento sposta le frequenze a priori:** i momenti rari vengono riconosciuti ma scattano
  anche fuori posto (§6.2).
- **La decelerazione di comfort non è nel prompt:** il prompt mostra lo stile di guida, ma ogni agente ha uno
  scarto casuale del ±10%, quindi la velocità per cedere si ricava solo in modo approssimato.
- **Durata degli episodi:** il train usa episodi da 120 s, il closed loop da 180 s.
- **Contesto di 4.096 token:** 42 prompt dell'incrocio del benchmark delle azioni non entrano con 1.024 token di
  risposta, per tutti i modelli.
