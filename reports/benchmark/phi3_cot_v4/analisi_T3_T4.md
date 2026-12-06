# Phi-3 v4 contro v3: perché T3 e T4 peggiorano

Analisi del 2026-12-06 sul benchmark di dominio (1346 domande, `data/benchmarks/domain`), con le risposte del v3
(`reports/benchmark/phi3_cot_v3`) e del v4 (`reports/benchmark/phi3_cot_v4`, copiate dalla workstation). Il
confronto appaiato è in `compare_phi3_cot_v3.json` (`scripts/compare_benchmark.py`). La correzione è la stessa sulle
due macchine: `src/benchmark/scoring.py` e `questions.jsonl` hanno lo stesso md5.

Tra v3 e v4 cambiano insieme i dati di guida (1.7.0 → 1.8.0, più il ribilanciamento dei momenti rari) e il question
answering (qa2 → qa3). Questa confusione era stata dichiarata prima dell'addestramento. Le attribuzioni qui sotto
sono quindi prove lessicali e correlazioni, non prove causali. In più c'è un solo addestramento per ricetta, quindi
la varianza tra due run non si può stimare.

## Numeri

| Gruppo | v3 | v4 | solo v3 | solo v4 | p (McNemar) |
|---|---|---|---|---|---|
| tutte | 0,765 | 0,829 | 138 | 224 | <0,0001 |
| T3 (chi arriva prima all'incrocio) | 0,840 | 0,673 | 42 | 17 | 0,0015 |
| T4 (distacco dal leader tra 3 s) | 0,687 | 0,613 | 28 | 17 | 0,135 |
| tipi addestrati (S1, S3, T1, T2) | 0,990 | 0,977 | 8 | 0 | 0,008 |

Il calo di T3 è reale. Quello di T4 non è significativo: l'intervallo bootstrap al 95% della differenza è
[−0,160; +0,013].

## T3: il v4 applica a dei tempi la procedura delle nuove primitive qa3

**Meccanismo principale.** qa3 ha aggiunto P10 (raggiungo la fine della corsia entro H s?) e P11 (entro davvero
nell'incrocio entro H s?). Queste primitive concludono con frasi come «Distance in H s = v × H … X m >= Y m: I get
there» e «>= …: kinematically I could reach». Lì il valore più grande vince: se la distanza che percorro supera
quella che mi separa dalla linea, ci arrivo. Il v4 trasferisce questo schema sui tempi di T3, dove invece il valore
più grande significa arrivare dopo.
- **Esempio, T3-084** (corretta: l'altro). Il v4 scrive «8.2 s >= 5.01 s: I reach first» e risponde «me».
- **Accuratezza con e senza `>=`.** Le risposte del v4 che contengono `>=` sono 47, con 28 errori (accuratezza
  0,40). Senza `>=` sono 103, con 21 errori (0,80).
- **Confronto diretto con il v3.** Un parser indipendente considera solo i casi con il proprio tempo a sinistra di
  `>=` e l'ETA annunciata a destra. Il v3 conclude «l'altro» in 8 casi su 8 (corretto); il v4 conclude «io» in 8
  casi su 8 (sbagliato).
- **Frasi nuove nel v4.**

  | Frase nelle risposte T3 | v3 | v4 |
  |---|---|---|
  | «Distance in» | 0 | 19 |
  | «I reach» | 0 | 57 |

  Queste frasi non compaiono in qa2 né nei due sottoinsiemi di guida effettivamente addestrati. qa3 invece ne ha
  centinaia di righe: 382 «>=: I get there» e 944 righe con lo schema distanza-raggiungimento.
- **I dati di guida non c'entrano per questo modo d'errore.** Le righe con `>=` sono addirittura diminuite (3722 →
  2970) e nessuna confronta due tempi in secondi, né in 1.7.0 né in 1.8.0.

**Altri modi d'errore sui 42 item persi.** Sono contati in modo che ogni item cada in una sola categoria:
- 12 decisioni che contraddicono il confronto appena scritto. Per esempio T3-012: «0.75 s < 4.81 s: ag_E_0 is
  already committed» e poi risponde ag_E_0;
- 12 riformulazioni distanza-raggiungimento, di cui 8 con un prodotto senza senso. Per esempio T3-082: «10.45 x
  49.1 = 512.0 m»;
- 6 differenze lette con il segno sbagliato: «1.59 − 2.72 = −1.13 s: a negative result means the other arrives
  first». Somigliano alle righe di differenza di P11, che concludono sempre «it arrives first»;
- 6 ETA dell'altro ricalcolata o «convertita» invece di essere letta. «Converted» compare in 20 risposte del v4 e
  in nessuna del v3;
- 4 risposte «tie», che non è mai la risposta giusta: in T3 i due tempi differiscono sempre di almeno 1,5 s. È un
  legame debole con i template di parità di 1.8.0 («we arrive together»: 840 → 1113 righe nel sottoinsieme);
- 1 operatore sbagliato e 1 tempo proprio sbagliato.

I campi del prompt vengono trascritti quasi sempre bene. Però circa 15 dei 42 item persi contengono numeri derivati
sbagliati, quindi non è solo un problema di come il confronto diventa risposta.

**Le nuove frasi d'apertura.** Formule come «one or the other», «not whether I can still…» e «one minus the other»
non sono copiate da nessun file. Il v4 ha generalizzato la forma «Asked: …, not …», che compare in 1835 righe di
qa3 e in nessuna di qa2 o dei dati di guida.

**Inversioni sui casi in cui arrivo prima io.** Quando la risposta corretta è «io», gli errori passano da 2 a 18.
Qui la fonte non si separa. Due candidati:
- **1.8.0:** il ribilanciamento ha aumentato le righe in cui un altro veicolo passa prima di me pur arrivando dopo
  (veicolo d'emergenza 19 → 131 righe, anti-starvation, deadlock). Nel mix del v3, «X goes before me» era
  giustificato dall'ETA 2,2 volte più spesso che da altre regole. Nel v4 il rapporto scende a circa 0,8.
- **qa3:** le righe di P11 in cui la cinematica mi favorisce ma passa l'altro.

La frase «already committed» è un tic preso da 1.8.0, ma non porta più errori della media (6/20).

**Una parte dello 0,84 del v3 era una scorciatoia.** Il v3 ha risposto correttamente a tutti i 52 item con
risposta «io» in cui non scriveva nessun confronto. In pratica, sulla classe facile, tendeva a dire «io» senza
calcolare. Il v4 invece calcola esplicitamente: guadagna sui casi in cui arriva prima l'altro (16 dei 17 item
guadagnati) e perde dove il calcolo esplicito va storto. Le risposte del v4 sono anche più lunghe: 429 caratteri
contro 290, 5,1 passi contro 4,0.

## T4: non significativo, ma con un meccanismo visibile

Nel complesso è rumore (28 contro 17, p = 0,135). Una regola semplice basata sulla velocità di avvicinamento
(«closing > 0» → il distacco diminuisce) fa 0,84 su questi 150 item. Il v4 la segue meno del v3: 110 risposte
concordi contro 120.

Il v4 sostituisce spesso il criterio di T4 con quello di T1, che è un tipo addestrato. Invece di confrontare il
distacco tra 3 s con quello attuale, lo confronta con il distacco di sicurezza.
- **Dove le due regole danno la stessa risposta** (112 item): 16 persi e 15 guadagnati, cioè rumore.
- **Dove danno risposte diverse** (38 item): 12 persi e 2 guadagnati (p = 0,013). Questo test è esplorativo,
  perché il sottoinsieme è stato scelto dopo aver letto le risposte.
- **lane_merge:** sono concentrati qui (13 persi, 1 guadagnato). In autostrada il distacco resta spesso sopra quello
  di sicurezza anche mentre si accorcia.
- **Lessico:** «closing speed» passa da 91 a 15 risposte. Compaiono parole dai dati di guida: «CACC» 0 → 14,
  «desired» 1 → 31, «equal» 0 → 29.
- **Decisioni contraddittorie:** la decisione contraddice la proiezione scritta nella riga prima 26 volte nel v4,
  11 nel v3.

L'esposizione al template di T1 è identica in qa2 e qa3, quindi la causa non si attribuisce.

## Tipi addestrati: 8 errori nuovi, ma non con il meccanismo di T3

- **Cause:** 4 disuguaglianze false (per esempio S1-070, una lista ordinata male), 3 campi di S3 inventati o
  saltati, 1 tempo assegnato all'intervallo sbagliato (T2).
- **Nessun troncamento**, e nessuna di queste risposte usa il lessico di T3.
- **Vittorie del v3 fortunate:** 3 delle 8 avevano un ragionamento rotto, quindi i peggioramenti netti sono 5.

## Cosa si può dire nella tesi

- Le primitive nuove di qa3 hanno insegnato S2 e T5, che sono saliti. Però la loro procedura si trasferisce anche su
  un tipo vicino non addestrato, T3, dove la semantica del confronto è opposta. È un trasferimento negativo
  documentato, e si può citare come limite dell'insegnamento per template.
- T4 non peggiora in modo dimostrabile. Il v4 però mostra lo stesso fenomeno: il criterio di un tipo addestrato
  (T1) prende il posto di quello richiesto.
- Per una prova causale servirebbe un'ablazione: per esempio 1.8.0 con qa2, oppure qa3 senza P10/P11, con lo stesso
  seed, valutata su T3. I checkpoint intermedi del v4 non ci sono (l'addestramento conserva solo gli ultimi due,
  `save_total_limit=2`), quindi la prova in corso è una sonda: l'adapter del v3 continuato con le righe P10/P11 di qa3,
  contro un controllo con lo stesso numero di passi sul mix del v3. Così si vede se il calo arriva insieme alle
  righe di qa3 o è una deriva generale.

## Riproducibilità

- **Analisi:** ogni cifra è stata ricontata in modo indipendente; dove un secondo conteggio ha corretto il
  primo, qui c'è la cifra corretta.
- **Dati e script:** le risposte (`responses.jsonl`, `scores.jsonl`) sono file locali, esclusi dal repository per
  dimensione: si rigenerano con `scripts/eval_benchmark.py`. Gli script di classificazione sono nell'archivio
  locale dell'autore, fuori dal repository.
- **Limiti:** le categorie vengono da classificatori a espressioni regolari, con un margine di circa ±2 item per
  categoria.
