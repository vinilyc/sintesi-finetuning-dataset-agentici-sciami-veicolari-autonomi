# Phi-3 v4 contro v3: benchmark delle azioni e calo nel convoglio

Analisi del 2026-12-06 sulle 600 scene del benchmark delle azioni (`data/benchmarks/action/samples.jsonl`, scene
uguali per tutti i modelli). Le risposte sono in `reports/benchmark/phi3_cot_{v3,v4}/action_responses.jsonl`. Le
etichette sono pulite: ricalcolando la regola dell'esperto dal prompt si riottiene l'etichetta in tutte le righe
del convoglio, sia nel benchmark sia nei dati di addestramento 1.7.0 e 1.8.0.

## Test appaiati

I test sono McNemar esatti; una risposta nulla conta come sbagliata.

| Gruppo | v3 | v4 | solo v3 | solo v4 | p |
|---|---|---|---|---|---|
| manovra, tutte | 0,805 | 0,837 | 14 | 33 | 0,008 |
| accordo completo, tutte | 0,773 | 0,805 | 23 | 42 | 0,025 |
| fusione, manovra | 0,860 | 0,902 | 4 | 13 | 0,049 |
| convoglio, accordo completo | 0,947 | 0,867 | 11 | 2 | 0,022 |
| incrocio, yield riconosciuti | 15/20 | 10/20 | 5 | 0 | 0,0625 |

Nessuno dei test resiste alla correzione di Holm sugli 8 test fatti. Inoltre le scene sono raggruppate per
episodio, quindi i p sono ottimistici. La direzione però è chiara: il v4 migliora la manovra nel complesso, e nel
convoglio perde accordo sulla velocità.

## Convoglio: il v4 inventa la perdita del V2V

**La regola dell'esperto.** Un membro del plotone passa all'ACC solo con i sensori (tempo di distanziamento 1,2 s
invece di 0,6 s, senza usare l'accelerazione del predecessore) quando non ha un messaggio del predecessore vecchio
al massimo 1,0 s (`STATE_TTL` in `src/agents/policies/convoy.py`). Nel prompt questo vuol dire: il messaggio del
predecessore non è nella casella dei messaggi ricevuti e non è in memoria come «received ≤ 1.0 s ago».

**Cosa fa il v4.** In 11 scene il v4 dichiara «No fresh V2V data from <predecessore>: falling back to sensor-only
ACC» quando il predecessore è fresco. Mantiene la manovra «follow», ma la distanza desiderata raddoppia e la
velocità obiettivo scende di 3,6–5,2 m/s. Nelle 3 scene in cui il V2V manca davvero, il v4 fa il ripiego in tutte
e 3, il v3 in nessuna (v4: precisione 3/14, richiamo 3/3).
- **Predecessore solo in memoria a 1,0 s:** succede in 3 scene. Per l'esperto il messaggio è fresco, il v4 fa il
  ripiego in tutte e 3. Nel sottoinsieme di addestramento del v4 le righe di questo tipo, senza ripiego, sono 27.
  Le righe con il messaggio in memoria a 1,5 o 2,0 s, che invece chiedono il ripiego, sono 148. Nel v3 erano 33
  contro 13.
- **Predecessore nella casella dei messaggi:** sono le altre 8 scene. In addestramento l'esperto non fa mai il
  ripiego in questo caso (0 righe su 1135). Gli errori sono più frequenti quando manca il messaggio di un altro
  membro (5 su 13), ma 3 delle 8 scene hanno la casella completa. Quindi l'ipotesi di una scorciatoia del tipo
  «V2V scarso → ripiego» è supportata solo in parte.

**Da dove viene.**
- **Esposizione:** le righe di ripiego nel sottoinsieme di addestramento passano da 25 su 2233 righe di convoglio
  (1,1%) nel v3 a 261 su 2233 (11,7%) nel v4, circa dieci volte tanto.
- **Origine dell'aumento:** viene dal bilanciamento per momento di 1.8.0 (`balance.by_moment`), che tiene intero il
  momento raro `cv_v2v_lost` e taglia le righe di routine. La quota di 250 del sottoinsieme non è la causa: senza
  quota le righe sarebbero 318.
- **Testo:** la frase di ripiego del convoglio è identica byte per byte in 1.7.0 e 1.8.0 (90 righe su 90).
- **Possibile concausa:** 1.8.0 ha anche riscritto e moltiplicato il ragionamento sulla perdita del V2V
  all'incrocio. Le righe con «V2V loss» passano da 99 a 369, quelle con «without V2V» da 343 a 752, e il v4 sbaglia
  allo stesso modo anche lì (vedi sotto). Un'inclinazione generale «V2V mancante → degrado» non si può escludere.
- **Fattore comune ai due modelli:** né il prompt né il ragionamento dicono mai l'età del messaggio rispetto alla
  soglia di 1,0 s. È una debolezza dei dati, ma è la stessa per v3 e v4, quindi non spiega la differenza.

**Effetto in closed loop.**
- **Frenate:** in 9 degli 11 casi il v4 comanda tra −3,6 e −4,9 m/s², ben oltre una frenata confortevole. Due
  superano il limite di 4,5 m/s² della policy.
- **Lo scudo non interviene:** controlla solo le risposte che non frenano quando l'esperto è in emergenza, mai le
  frenate eccessive.
- **Cosa ci si aspetta:** SUMO limita la frenata a 4,5 m/s² ed evita i tamponamenti, quindi più che collisioni ci
  si aspettano onde di frenata lungo il plotone. Lo stesso controllo CACC dell'esperto amplifica già i cali
  saturati: in 55 episodi dell'esperto su 100 un membro frena a −4,5 m/s² mentre il leader non scende sotto
  −0,5 m/s².
- **Misura:** servono episodi di convoglio in closed loop. Sono in preparazione: nominale più i 5 casi limite,
  seed 20000–20005.

## Gli altri momenti rari ribilanciati

TP, FP e FN sono veri positivi, falsi positivi e casi mancati (le risposte nulle contano come mancati), contati
sulle 600 scene.

| Momento | positivi dell'esperto | v3 TP/FP/FN | v4 TP/FP/FN |
|---|---|---|---|
| convoglio, V2V perso | 3 | 0/0/3 | 3/11/0 |
| incrocio, claim mancante | 17 | 0/0/17 | 6/12/11 |
| incrocio, veicoli legacy | 7 | 1/0/6 | 0/5/7 |
| incrocio, veicolo non annunciato dentro | 5 | 0/1/5 | 0/3/5 |
| fusione, promessa di precedenza | 4 | 0/0/4 | 4/0/0 |
| incrocio, regola dell'attesa | 32 | 14/8/18 | 19/…/13 |

Lo schema si ripete: i momenti più moltiplicati dal bilanciamento ora vengono riconosciuti, ma scattano anche dove
non dovrebbero. Il caso più netto riguarda proprio la perdita del V2V e il claim mancante.

**Calo delle precedenze all'incrocio** (5 perse, 0 guadagnate; 4 vengono dallo stesso episodio, seed02091). In 4
casi il v4 risponde «stop» a 9–52 m dalla linea. La policy offre «stop» solo sotto i 6 m, e in addestramento
nessuna riga si ferma alla linea da più lontano. Anche qui conta il bilanciamento di 1.8.0: tra le righe in cui
un altro veicolo ha la precedenza, lo stop passa dal 33% (v3) al 59% (v4). Il quinto caso è un confronto degli
ETA alla rovescia. Va aggiunto un altro caso di stop lontano (seed02097/ag_W_6/730, a 83 m), dove però la risposta
corretta non era yield.

## Conclusioni

- **Nel complesso:** il v4 è migliore del v3 sulle azioni (+3,2 punti di manovra, p = 0,008) e riconosce molti
  momenti rari che il v3 ignorava.
- **Il costo:** il bilanciamento per momento di 1.8.0 ha spostato le frequenze a priori. Il modello applica la
  regola rara anche quando non serve: ripiego ACC nel convoglio, claim mancante all'incrocio, stop lontano dalla
  linea.
- **Come attribuirlo:** è un effetto dell'esposizione, ricostruita esattamente sui due sottoinsiemi di
  addestramento. Non è una prova causale, perché c'è un solo addestramento per ricetta e qa3 cambia insieme.
- **Correzioni possibili per una versione successiva:**
  - mostrare nel prompt e nel ragionamento l'età del messaggio del predecessore rispetto alla soglia, per esempio
    «received 0.5 s ago ≤ 1.0 s: fresh»;
  - aggiungere esempi di contrasto vicini alla soglia di 1,0 s;
  - moderare il bilanciamento per momento invece di tenere interi i momenti rari.

Le risposte (`action_responses.jsonl`) sono file locali, esclusi dal repository per dimensione: si rigenerano con
`scripts/eval_benchmark.py`. Gli script dell'analisi sono nell'archivio locale dell'autore, fuori dal repository.
