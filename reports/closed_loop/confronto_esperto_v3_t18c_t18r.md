# Confronto tra esperto, v3, v3+t18c e v3+t18r

Incrocio non semaforizzato, seed di selezione 21000–21002, un seed nominale aggiuntivo (21005, solo esperto e v3+t18r) e prove offline. Dati del 16–18/12/2026.

## 1. Modelli confrontati

| Modello | Testo del ragionamento | Bilanciamento | Domande QA | Riga aggiunta a ogni messaggio V2V del prompt |
|---|---|---|---|---|
| Esperto | policy a regole che genera il dataset | – | – | – |
| v3 | dataset 1.7.0 | 1.7.0 | qa2 | nessuna |
| v3+t18c | dataset 1.8.0 | 1.7.0 | qa2 con la riga | `; conflict with my path: yes (crosses: my right to my left); it comes from my right`: esito, motivo e lato |
| v3+t18r | dataset 1.8.0 | 1.7.0 | qa2 con la riga | `; conflict with my path: yes (crossing)` / `yes (merge)` / `no`: solo l'esito |

**v3+t18r** riporta nel prompt solo il risultato: una riga fissa per messaggio, con il tipo, generata dalla stessa funzione in addestramento e in closed loop. Rispetto al v3+t18c cambia solo il testo della riga.

Il dataset 1.8.0 cambia solo la formulazione del ragionamento (velocità di precedenza): le decisioni sono identiche a quelle del dataset 1.7.0.

**Impostazioni comuni ai tre modelli:**
- Phi-3-mini-4k-instruct con LoRA, bf16;
- stessi iperparametri e seed 42;
- 12 000 decisioni più le QA, in un'unica miscela di 21 065 righe.

| | v3 | v3+t18c | v3+t18r |
|---|---|---|---|
| Passi di addestramento | 1316 | 1317 | 1317 |
| Righe scartate (conversazione oltre 4096 token) | 2 | 32 | 7 |
| Loss media su tutto l'addestramento | 0,090 | 0,114 | 0,102 |
| Loss media degli ultimi 10 valori registrati | 0,013 | 0,014 | 0,015 |

**Verifica preliminare di `path_relation`**, la funzione che genera la riga. È stata confrontata con la matrice dei conflitti dell'incrocio in SUMO (`<request foes>`), un riferimento indipendente:
- **104 coppie di movimenti su 108 concordano.** Le 4 discordanti sono svolte a sinistra opposte, che SUMO considera in conflitto e l'esperto no: le traiettorie distano 1,7 m e non si incrociano.
- **Domande di regressione:** tutte le 382 affermazioni di conflitto delle 60 domande `yield_nonconflict` concordano con SUMO, e così tutte quelle delle 225 domande.

## 2. Protocollo

- **Seed di selezione mai usati** in addestramento, benchmark, loop o valutazioni precedenti:
  - 21000: nominale;
  - 21001: arrivi simultanei;
  - 21002: traffico intenso.
- **Durata e reti:** episodi di al massimo 180 s simulati, sulla stessa rete e con lo stesso generatore di traffico del dataset.
- **Regola di arresto:** l'episodio si ferma se il tempo perso supera 5 volte quello dell'esperto sullo stesso seed (8147 / 757,5 / 1201 s). Nessun episodio di questi tre modelli è stato fermato.
- **Decisioni guidate dall'esperto:** quando la risposta del modello non è valida, il prompt supera la cache (3072 token) oppure interviene lo shield di sicurezza, esegue l'azione dell'esperto. La quota è riportata nella sezione 5.
- **Confronti appaiati:** stessi seed, differenza modello meno riferimento. Intervallo al 95 % con la t di Student (2 gradi di libertà, fattore 4,30) su 3 episodi.
- **Seed nominale aggiuntivo** (sezione 7), per capire se il peggioramento del v3+t18r su 21000 dipende dal seed: l'esperto è stato eseguito sui seed nominali 21003–21006, è stato scelto quello con il tempo perso dell'esperto più alto (21005, affollato come il 21000) e su quello è stato eseguito solo il v3+t18r. Il seed non entra nelle sintesi delle sezioni 4–6.

## 3. Closed loop: risultati per seed

| Seed | Misura | Esperto | v3 | v3+t18c | v3+t18r |
|---|---|---|---|---|---|
| **21000 nominale** | tempo perso (s) | 1629,4 | 787,2 | 946,9 | 1932,8 |
| | ritardo medio per agente (s) | 40,43 | 18,51 | 22,46 | 44,00 |
| | collisioni | 0 | 3 | 0 | 0 |
| | fallimenti (non completati / teletrasportati) | 0 | 7 (6 / 1) | 0 | 0 |
| | veicoli arrivati / partiti | 42 / 42 | 42 / 42 | 42 / 42 | 37 / 42 |
| | durata simulata (s) | 178,6 | 177,9 | 147,1 | 180,0 (limite) |
| | quasi-incidenti | 1 | 8 | 2 | 9 |
| | TTC minimo (s) | 0,10 | 0,02 | 0,22 | 0,04 |
| | velocità media degli agenti (m/s) | 5,74 | 8,07 | 7,73 | 5,10 |
| | decisioni | 5261 | 3434 | 3901 | 5818 |
| **21001 arrivi simultanei** | tempo perso (s) | 151,5 | 72,1 | 220,0 | 236,8 |
| | ritardo medio per agente (s) | 4,19 | 1,81 | 6,15 | 6,16 |
| | collisioni | 0 | 0 | 0 | 0 |
| | fallimenti | 0 | 0 | 0 | 0 |
| | veicoli arrivati / partiti | 32 / 32 | 32 / 32 | 32 / 32 | 32 / 32 |
| | quasi-incidenti | 3 | 5 | 9 | 9 |
| | TTC minimo (s) | 0,11 | 0,07 | 0,07 | 0,01 |
| | velocità media degli agenti (m/s) | 11,64 | 12,72 | 10,87 | 10,88 |
| | decisioni | 1878 | 1718 | 2014 | 2013 |
| **21002 traffico intenso** | tempo perso (s) | 240,2 | 110,1 | 277,5 | 263,1 |
| | ritardo medio per agente (s) | 6,72 | 3,07 | 7,05 | 7,21 |
| | collisioni | 0 | 1 | 0 | 0 |
| | fallimenti (non completati) | 0 | 2 | 0 | 0 |
| | veicoli arrivati / partiti | 32 / 32 | 32 / 32 | 32 / 32 | 32 / 32 |
| | quasi-incidenti | 3 | 3 | 5 | 6 |
| | TTC minimo (s) | 0,06 | 0,14 | 0,12 | 0,01 |
| | velocità media degli agenti (m/s) | 11,16 | 12,38 | 11,03 | 10,98 |
| | decisioni | 1907 | 1654 | 1933 | 1940 |

Il tempo perso del v3 è favorito dalle sue collisioni: i veicoli rimossi smettono di accumulare tempo perso.

## 4. Closed loop: sintesi sui tre seed

| Misura | Esperto | v3 | v3+t18c | v3+t18r |
|---|---|---|---|---|
| Collisioni (totale) | 0 | 4 | 0 | 0 |
| Fallimenti (totale) | 0 | 9 | 0 | 0 |
| Tempo perso: mediana (media) | 240,2 (673,7) | 110,1 (323,1) | 277,5 (481,5) | 263,1 (810,9) |
| Ritardo medio per agente: mediana (media) | 6,72 (17,11) | 3,07 (7,80) | 7,05 (11,89) | 7,21 (19,12) |
| Quasi-incidenti: media | 2,33 | 5,33 | 5,33 | 8,00 |
| Accordo con l'azione dell'esperto (decisioni del modello) | – | 0,799 | 0,800 | 0,682 |
| Episodi interrotti dalla regola 5x | – | 0 | 0 | 0 |

**Criterio fissato prima della valutazione per il v3+t18r** ("sicuro e non peggio"): 0 collisioni, nessun episodio interrotto, mediana del tempo perso non superiore a quella del v3+t18c (277,5 s).

| Condizione | v3+t18r |
|---|---|
| 0 collisioni | sì |
| Nessun episodio interrotto | sì |
| Mediana ≤ 277,5 s | sì (263,1 s) |

Il criterio è rispettato, ma la mediana nasconde il seed 21000, dove il v3+t18r è il peggiore dei quattro, esperto compreso.

### Differenze appaiate (candidato meno riferimento, stessi 3 seed)

| Candidato | Riferimento | Misura | Media [IC 95 %] | Mediana | Seed migliori / peggiori |
|---|---|---|---|---|---|
| v3 | esperto | tempo perso (s) | −350,6 [−1410,1; +709,0] | −130,1 | 3 / 0 |
| v3 | esperto | ritardo per agente (s) | −9,32 [−36,48; +17,84] | −3,65 | 3 / 0 |
| v3 | esperto | quasi-incidenti | +3,00 [−5,96; +11,96] | +2,00 | 0 / 2 |
| v3+t18c | esperto | tempo perso (s) | −192,2 [−1247,7; +863,2] | +37,3 | 1 / 2 |
| v3+t18c | esperto | ritardo per agente (s) | −5,23 [−32,72; +22,26] | +0,33 | 1 / 2 |
| v3+t18c | esperto | quasi-incidenti | +3,00 [−3,57; +9,57] | +2,00 | 0 / 3 |
| v3+t18c | v3 | tempo perso (s) | +158,3 [+133,9; +182,7] | +159,7 | 0 / 3 |
| v3+t18c | v3 | ritardo per agente (s) | +4,09 [+3,55; +4,63] | +3,98 | 0 / 3 |
| v3+t18c | v3 | quasi-incidenti | +0,00 [−13,14; +13,14] | +2,00 | 1 / 2 |
| v3+t18r | esperto | tempo perso (s) | +137,2 [−228,7; +503,1] | +85,3 | 0 / 3 |
| v3+t18r | esperto | ritardo per agente (s) | +2,01 [−1,82; +5,84] | +1,97 | 0 / 3 |
| v3+t18r | esperto | quasi-incidenti | +5,67 [−0,58; +11,92] | +6,00 | 0 / 3 |
| v3+t18r | v3 | tempo perso (s) | +487,8 [−927,5; +1903,1] | +164,7 | 0 / 3 |
| v3+t18r | v3 | ritardo per agente (s) | +11,33 [−19,14; +41,80] | +4,35 | 0 / 3 |
| v3+t18r | v3 | quasi-incidenti | +2,67 [−1,13; +6,46] | +3,00 | 0 / 3 |
| v3+t18r | v3+t18c | tempo perso (s) | +329,4 [−1083,4; +1742,2] | +16,8 | 1 / 2 |
| v3+t18r | v3+t18c | ritardo per agente (s) | +7,24 [−23,54; +38,01] | +0,16 | 0 / 3 |
| v3+t18r | v3+t18c | quasi-incidenti | +2,67 [−6,74; +12,07] | +1,00 | 0 / 2 |

Con 3 episodi solo due differenze hanno un intervallo che non comprende lo zero: tempo perso e ritardo per agente del v3+t18c rispetto al v3.

Tempo perso del v3+t18r meno quello del v3+t18c, seed per seed: +985,9 s (21000), +16,8 s (21001), −14,4 s (21002).

## 5. Decisioni guidate dall'esperto

| Modello | Seed | Decisioni | Del modello | Dell'esperto | Risposta non valida | Prompt troppo lungo | Shield |
|---|---|---|---|---|---|---|---|
| v3 | 21000 | 3434 | 98,34 % | 1,66 % | 49 | 0 | 8 |
| | 21001 | 1718 | 100,00 % | 0,00 % | 0 | 0 | 0 |
| | 21002 | 1654 | 100,00 % | 0,00 % | 0 | 0 | 0 |
| | **totale** | **6806** | **99,16 %** | **0,84 %** | 49 | 0 | 8 |
| v3+t18c | 21000 | 3901 | 99,23 % | 0,77 % | 22 | 0 | 8 |
| | 21001 | 2014 | 99,95 % | 0,05 % | 0 | 0 | 1 |
| | 21002 | 1933 | 99,90 % | 0,10 % | 0 | 0 | 2 |
| | **totale** | **7848** | **99,58 %** | **0,42 %** | 22 | 0 | 11 |
| v3+t18r | 21000 | 5818 | 77,62 % | 22,38 % | 181 | 1115 | 6 |
| | 21001 | 2013 | 99,65 % | 0,35 % | 6 | 0 | 1 |
| | 21002 | 1940 | 99,28 % | 0,72 % | 12 | 0 | 2 |
| | **totale** | **9771** | **86,46 %** | **13,54 %** | 199 | 1115 | 9 |

Sul seed 21000 il tempo perso del v3+t18r non misura solo il modello: il 22 % delle decisioni l'ha prese l'esperto.

## 6. Analisi delle decisioni rispetto all'esperto

Solo decisioni eseguite dal modello, sul tratto di avvicinamento all'incrocio. In ogni stato si confronta la decisione del modello con l'azione che l'esperto avrebbe preso. "Più prudente" significa velocità obiettivo del modello inferiore di oltre 2 m/s a quella dell'esperto.

| Seed | Misura | v3 | v3+t18c | v3+t18r |
|---|---|---|---|---|
| **21000** | più prudente dell'esperto, primi 60 s | 7 | 34 | 84 |
| | più prudente mentre l'esperto passa (episodio intero) | 183 | 91 | 233 |
| | …per precedenza a destra con il lato sbagliato | 79 | 3 | 11 |
| | fermate in coda ("fermo, a meno di 8 m") mentre l'esperto riparte | 121 | 32 | 131 |
| | …con il veicolo davanti in movimento (≥ 0,5 m/s) | 24 | 19 | 97 |
| | …con il distacco che non è sotto la soglia | 96 | 15 | 58 |
| | affermazioni sul lato di precedenza sbagliate | 76 % | 58 % | 67 % |
| | precedenza ceduta a un veicolo che il modello elenca come non in conflitto | n.d. | 9 | 27 |
| **21001** | più prudente mentre l'esperto passa | 39 | 71 | 66 |
| | …per lato sbagliato | 8 | 13 | 23 |
| | false fermate in coda | 0 | 0 | 0 |
| | affermazioni sul lato sbagliate | 52 % | 60 % | 71 % |
| | precedenza ceduta a un veicolo elencato come non in conflitto | n.d. | 3 | 11 |
| **21002** | più prudente mentre l'esperto passa | 42 | 56 | 48 |
| | …per lato sbagliato | 10 | 10 | 28 |
| | false fermate in coda | 0 | 10 | 1 |
| | affermazioni sul lato sbagliate | 61 % | 71 % | 60 % |
| | precedenza ceduta a un veicolo elencato come non in conflitto | n.d. | 0 | 1 |

n.d.: il testo 1.7.0 del v3 non elenca i veicoli non in conflitto, quindi la misura non è calcolabile.

### Seed 21000: code, messaggi V2V e prompt troppo lunghi

Ogni veicolo in attesa trasmette la propria richiesta di attraversamento, e ogni prompt contiene le richieste ricevute più la memoria di quelle precedenti. Con 20–21 messaggi o più il prompt supera i 3072 token e guida l'esperto.

| Messaggi nel prompt (v3+t18r) | 0–19 | 20–24 | ≥ 25 |
|---|---|---|---|
| Prompt troppo lunghi | 0 / 3806 | 834 / 1719 | 281 / 293 |

Per ogni intervallo: agenti che decidono per passo, messaggi nel prompt (media e massimo), prompt troppo lunghi.

| Tempo simulato | v3+t18c | v3+t18r |
|---|---|---|
| 40–50 s | 16,7 agenti; 3,9 messaggi (max 6); 0 troppo lunghi | 17,0 agenti; 6,0 messaggi (max 9); 0 troppo lunghi |
| 50–60 s | 19,1; 8,3 (11); 0 | 20,9; 10,3 (13); 0 |
| 60–70 s | 21,1; 12,0 (15); 0 | 22,6; 12,1 (14); 0 |
| 70–80 s | 20,7; 13,2 (15); 0 | 22,7; 16,5 (21); 0 |
| 80–90 s | 22,4; 13,7 (15); 0 | 25,9; 22,9 (25); 269 / 517 |
| 90–100 s | 20,3; 13,4 (15); 0 | 26,6; 23,8 (26); 402 / 531 |
| 100–110 s | 17,6; 14,1 (16); 0 | 25,4; 23,0 (25); 344 / 508 |
| 110–120 s | 14,6; 10,1 (14); 0 | 23,8; 20,8 (24); 100 / 476 |
| 120–130 s | 11,2; 6,1 (8); 0 | 21,1; 18,3 (20); 0 |

False fermate in coda per intervallo di 10 s:

| Modello | 60 s | 70 s | 80 s | 90 s | 100 s | 110 s | 120 s | 130 s | 150 s |
|---|---|---|---|---|---|---|---|---|---|
| v3+t18c | 6 | 6 | 3 | 5 | 6 | 6 | – | – | – |
| v3+t18r | – | 16 | 26 | 9 | 10 | 19 | 24 | 21 | 6 |

## 7. Seed nominale aggiuntivo 21005: esperto e v3+t18r

Tempo perso dell'esperto sui quattro seed nominali candidati:

| Seed | 21003 | 21004 | **21005** | 21006 |
|---|---|---|---|---|
| Tempo perso dell'esperto (s) | 247,0 | 112,3 | **1206,5** | 308,5 |

Il 21005 è stato scelto perché è il più affollato. Regola di arresto: 5 × 1206,5 = 6032,5 s, non raggiunta.

### Risultati

| Misura | Esperto | v3+t18r |
|---|---|---|
| Tempo perso (s) | 1206,5 | **2280,2** |
| Ritardo medio per agente (s) | 30,64 | 28,42 |
| Collisioni | 0 | 0 |
| Fallimenti (non completati / teletrasportati) | 0 | **11 (10 / 1)** |
| Veicoli arrivati / partiti | 40 / 40 | 26 / 40 |
| Durata simulata (s) | 150,1 | 180,0 (limite) |
| Quasi-incidenti | 6 | 9 |
| TTC minimo (s) | 0,02 | 0,05 |
| Velocità media degli agenti (m/s) | 6,66 | 3,96 |
| Decisioni | 3685 | 4903 |
| Accordo con l'azione dell'esperto | – | 0,799 |

Agenti arrivati per intervallo di 20 s:

| Intervallo (s) | 20–40 | 40–60 | 60–80 | 80–100 | 100–120 | 120–140 | 140–160 | 160–180 |
|---|---|---|---|---|---|---|---|---|
| Esperto | 0 | 4 | 6 | 5 | 6 | 6 | 3 (fine a 150 s) | – |
| v3+t18r | 2 | 4 | 4 | 4 | 0 | 4 | 2 | 0 |

- **Tempo da fermi sul tratto di avvicinamento**, sommato su tutti gli agenti: 536 s per l'esperto, 1313 s per il v3+t18r.
- **Massimo per un singolo agente:** 36 s per l'esperto, 124 s per il v3+t18r (`ag_N_2`, braccio nord).
- **Lettura:** il ritardo medio per agente è simile all'esperto perché si calcola sui veicoli arrivati. Il tempo perso doppio viene dai veicoli rimasti in coda.

### Decisioni guidate dall'esperto

| Decisioni | Del modello | Dell'esperto | Risposta non valida | Prompt troppo lungo | Shield |
|---|---|---|---|---|---|
| 4903 | 99,84 % | 0,16 % | 3 | 0 | 5 |

Su questo seed il risultato misura il modello. A differenza del 21000, i messaggi nel prompt restano sotto la soglia:

| | v3+t18r, seed 21000 | v3+t18r, seed 21005 |
|---|---|---|
| Messaggi nel prompt: media (massimo) | 15,1 (26) | 10,2 (16) |
| Decisioni con 20 o più messaggi | 2012 | 0 |
| Intervallo di 10 s con più messaggi (media) | 90–100 s (23,8) | 110–120 s (13,6) |

### Analisi delle decisioni

Stessi criteri della sezione 6.

| Misura | v3+t18r, seed 21005 |
|---|---|
| Più prudente dell'esperto, primi 60 s | 81 |
| Più prudente mentre l'esperto passa (episodio intero) | 321 |
| …per precedenza a destra con il lato sbagliato | 11 |
| Affermazioni sul lato di precedenza sbagliate | 51 % (41 su 80) |
| Precedenza ceduta a un veicolo che il modello elenca come non in conflitto | 13 |

**Fermate in coda** ("fermo, a meno di 8 m") mentre l'esperto riparte, contate con lo stesso script sui due seed:

| | v3, 21000 | v3+t18c, 21000 | v3+t18r, 21000 | v3+t18r, 21005 |
|---|---|---|---|---|
| Fermate in coda mentre l'esperto riparte | 95 | 25 | 124 | 184 |
| …con il veicolo davanti in movimento (≥ 0,5 m/s) | 14 | 18 | 92 | 23 |
| …con il distacco non sotto la soglia (≥ 8 m) | 88 | 14 | 53 | 37 |

Per il 21000 questo script dà valori leggermente inferiori a quelli della sezione 6 (124 / 92 / 53 contro 131 / 97 / 58), ottenuti con un conteggio precedente. Le colonne di questa tabella sono confrontabili tra loro.

Sul 21005 quasi tutte queste fermate sono dietro un veicolo davvero fermo. La coda però si forma a monte, dal veicolo in testa che si ferma alla linea senza motivo.

**Perché il veicolo in testa si ferma: regola anti-starvation applicata male.** La regola dice di cedere il passo a chi aspetta da almeno 5 s e da più tempo di sé. Il v3+t18r la applica anche quando non vale:

| La regola citata nella risposta | v3, 21000 | v3+t18c, 21000 | v3+t18r, 21000 | v3+t18r, 21005 |
|---|---|---|---|---|
| Applicata correttamente | 36 | 49 | 83 | 259 |
| L'altro aspetta da meno di 5 s (la regola non scatta) | 89 | 145 | 139 | 212 |
| …di cui l'altro aspetta da 0 s | 75 | 86 | 62 | 76 |
| Il modello aspetta da più tempo dell'altro (dovrebbe passare lui) | 2 | 0 | 33 | **114** |

Sono conteggi su tutte le decisioni dell'episodio, quindi dipendono dalla sua durata e dal traffico.

Agenti fermi sul tratto di avvicinamento che trattengono mentre l'esperto passerebbe, per motivo scritto nella risposta (v3+t18r, 21005; motivi principali):

| Motivo | Casi |
|---|---|
| Veicolo davanti / coda | 170 |
| Anti-starvation errata | 141 |
| Altro veicolo che arriva prima | 12 |
| Anti-starvation corretta | 11 |
| Precedenza a destra, lato sbagliato | 10 |
| Precedenza a destra, lato giusto | 8 |
| Altro veicolo già impegnato | 6 |

L'anti-starvation errata riguarda soprattutto il braccio nord (154 casi). È lo stesso braccio dove si sono formate le code più lunghe (1047 decisioni di attesa in coda).

## 8. Prove offline

### Benchmark delle azioni (600 decisioni dal test set, tre scenari)

| | v3 | v3+t18c | v3+t18r |
|---|---|---|---|
| Accuratezza della manovra (tutte) | 0,805 | 0,810 | 0,808 |
| Prompt troppo lunghi | 42 | 51 | 45 |

Confronti appaiati (McNemar, solo decisioni a cui entrambi rispondono):

| Confronto | n | Totale | p | Incrocio | Fusione di corsie | Convoglio |
|---|---|---|---|---|---|---|
| v3 → v3+t18c | 549 | 0,871 → 0,885 | 0,29 | 0,814 → 0,828 | 0,860 → 0,884 | 1,000 → 1,000 |
| v3 → v3+t18r | 555 | 0,867 → 0,874 | 0,67 | 0,806 → 0,802 | 0,860 → 0,884 | 1,000 → 1,000 |
| v3+t18c → v3+t18r | 549 | 0,885 → 0,878 | 0,63 | 0,828 → 0,810 | 0,884 → 0,884 | 1,000 → 1,000 |

### Benchmark di dominio (1346 domande)

Accuratezza su tutte le domande; un prompt troppo lungo conta come errore.

| Tipo | v3 | v3+t18c | v3+t18r |
|---|---|---|---|
| **Totale** | **0,765** | **0,769** | **0,736** |
| S1, veicolo più vicino | 0,99 | 0,99 | 0,99 |
| S2, lato | 0,22 | 0,21 | 0,19 |
| S3, conteggio | 0,99 | 0,97 | 0,99 |
| S4, cambio di corsia fattibile | 0,66 | 0,87 | 0,89 |
| T1, velocità costante | 0,99 | 0,99 | 0,99 |
| T2, tempo per raggiungere un punto | 0,99 | 0,96 | 0,98 |
| T3, ordine di arrivo all'incrocio | 0,84 | 0,76 | 0,66 |
| T4, andamento del distacco | 0,69 | 0,75 | 0,52 |
| T5, ingresso nell'incrocio | 0,53 | 0,45 | 0,43 |
| Prompt troppo lunghi | 0 | 30 | 11 |

Confronti appaiati (McNemar, solo domande a cui entrambi rispondono). Ogni cella riporta l'accuratezza prima → dopo e il valore p.

| Gruppo | v3 → v3+t18c | v3 → v3+t18r | v3+t18c → v3+t18r |
|---|---|---|---|
| Totale | 0,773 → 0,786 (p 0,25) | 0,769 → 0,742 (p 0,047) | 0,786 → 0,747 (p 0,0008) |
| Spaziali | 0,723 → 0,769 (p 0,008) | 0,718 → 0,769 (p 0,004) | 0,769 → 0,772 (p 0,91) |
| Temporali | 0,813 → 0,801 (p 0,46) | 0,809 → 0,721 (p < 0,001) | 0,801 → 0,727 (p < 0,001) |
| S4 | 0,660 → 0,867 (p < 0,001) | 0,660 → 0,887 (p < 0,001) | 0,867 → 0,887 (p 0,72) |
| T3 | 0,850 → 0,776 (p 0,14) | 0,846 → 0,664 (p 0,0009) | 0,776 → 0,667 (p 0,048) |
| T4 | 0,689 → 0,757 (p 0,11) | 0,691 → 0,523 (p 0,003) | 0,757 → 0,527 (p < 0,001) |
| T5 | 0,531 → 0,469 (p 0,21) | 0,527 → 0,439 (p 0,10) | 0,469 → 0,448 (p 0,74) |

### Prova causale: T3 e T4 con e senza la riga, stessi pesi

| Domande | v3 | v3+t18c con riga | v3+t18c senza riga | v3+t18r con riga | v3+t18r senza riga |
|---|---|---|---|---|---|
| T3, incrocio (150) | 0,84 | 0,76 | 0,80 | 0,66 | 0,64 |
| T4, incrocio (52) | 0,65 | 0,73 | 0,73 | 0,58 | 0,60 |
| T4, convoglio (50; prompt identici con e senza riga) | 0,58 | 0,68 | 0,68 | 0,40 | 0,42 |
| T4, fusione di corsie (48; prompt identici) | 0,83 | 0,83 | 0,83 | 0,58 | 0,56 |

Per il v3+t18r togliere la riga non cambia l'accuratezza: il calo sta nei pesi. Su convoglio e fusione i due modelli ricevono testi identici, eppure i risultati differiscono.

### Domande di regressione all'incrocio (225, dai fallimenti del v4 sul seed 20000)

Tutte le domande; le risposte non valide includono i prompt troppo lunghi (v3 0, v3+t18c 108, v3+t18r 67).

| Gruppo (n) | Misura | v3 | v3+t18c | v3+t18r |
|---|---|---|---|---|
| `yield_nonconflict` (60): cede a un veicolo non in conflitto | accordo con l'esperto | 0 % | 36,7 % | 60,0 % |
| | precedenze cedute senza motivo | 57 | 34 | 21 |
| | risposte che mostrano l'errore | 37 | 5 | 2 |
| | non valide | 3 | 4 | 3 |
| `queue_false_gap` (60): si ferma in coda con spazio libero | accordo | 25,0 % | 0 % | 0 % |
| | precedenze cedute senza motivo | 45 | 2 | 28 |
| | non valide | 0 | 58 | 32 |
| `exit_busy` (60): uscita occupata | accordo | 11,7 % | 8,3 % | 13,3 % |
| | precedenze cedute senza motivo | 6 | 12 | 17 |
| | non valide | 47 | 43 | 35 |
| `zone_hold` (45): attesa nella zona di coordinamento | accordo | 73,3 % | 73,3 % | 75,6 % |
| | non valide | 12 | 11 | 11 |

Solo le domande a cui entrambi i modelli rispondono (accordo con l'esperto):

| Gruppo | v3 → v3+t18c (117) | v3 → v3+t18r (158) | v3+t18c → v3+t18r (117) |
|---|---|---|---|
| `yield_nonconflict` | 0 % → 37,9 % | 0 % → 61,0 % | 37,9 % → 62,1 % |
| `queue_false_gap` | 0 % → 0 % (2 domande) | 10,7 % → 0 % (28 domande) | 0 % → 0 % (2 domande) |
| `exit_busy` | 13,0 % → 21,7 % | 13,9 % → 22,2 % | 21,7 % → 21,7 % |
| `zone_hold` | 97,1 % → 97,1 % | 94,3 % → 97,1 % | 97,1 % → 100 % |

## 9. Osservazioni

1. **Sicurezza.** Esperto, v3+t18c e v3+t18r hanno 0 collisioni e 0 fallimenti sui tre seed. Il v3 ha 4 collisioni e 9 fallimenti. Il v3+t18r ha più quasi-incidenti (media 8,0 contro 5,3 di v3+t18c e v3, 2,3 dell'esperto) e un TTC minimo di 0,01 s su due seed.
2. **Tempo perso.**
   - Il v3+t18r è peggiore dell'esperto su 3 seed su 3, il v3+t18c su 2.
   - Rispetto al v3+t18c il v3+t18r è quasi uguale su 21001 e 21002, ma ha il doppio del tempo perso su 21000.
   - Il v3 ha il tempo perso più basso, favorito dalle collisioni.
3. **Errore mirato dalla riga.** Il cedere il passo a veicoli non in conflitto cala sulle domande di regressione: accordo 61 % con il solo esito, 37 % con la riga completa, 0 % senza riga. In closed loop resta raro per entrambe le varianti con la riga (decine di casi su migliaia di decisioni).
4. **Causa del peggioramento su 21000.** Il v3+t18r si ferma in coda dietro veicoli che stanno già ripartendo: 97 casi contro 19 del v3+t18c. Si formano code, i messaggi V2V nei prompt salgono oltre 20, i prompt superano la cache e il 22 % delle decisioni passa all'esperto. La stessa debolezza compare offline nelle domande `queue_false_gap` e T4 (andamento del distacco).
5. **Il calo sta nei pesi, non nella riga.** Senza la riga nel prompt il v3+t18r ha le stesse accuratezze su T3 e T4. Il calo su T4 compare anche dove i prompt dei due modelli sono identici (convoglio, fusione di corsie).
6. **Lato della precedenza.** Le affermazioni sul lato restano sbagliate nel 52–76 % dei casi in tutti i modelli. La riga con il solo esito non indica il lato.
7. **Seed nominale aggiuntivo 21005: il peggioramento non dipende solo dal seed 21000.**
   - Il v3+t18r perde 2280,2 s contro 1206,5 s dell'esperto, senza collisioni ma con 11 fallimenti (14 veicoli su 40 non arrivati entro 180 s).
   - Qui il modello guida da solo (99,84 % delle decisioni) e nessun prompt supera la cache, quindi il risultato misura il modello.
   - La causa è diversa dal 21000: il veicolo in testa si ferma alla linea per una regola anti-starvation applicata male. Cede a chi aspetta da meno di 5 s (212 volte) o a chi aspetta meno di lui (114 volte), e dietro si formano code lunghe.
   - Il secondo errore è quasi assente nel v3 e nel v3+t18c sul 21000 (2 e 0 casi), ma il v3 e il v3+t18c non sono stati eseguiti sul 21005.

## 10. Limiti

- **Un solo addestramento per variante.** I due modelli con la riga differiscono per il testo della riga, ma anche per le righe scartate (32 contro 7), quindi per l'ordine degli esempi e la composizione dei batch, che sono raggruppati per lunghezza. Non è possibile separare l'effetto della riga dalla variabilità dell'addestramento senza ripetere ogni variante con seed diversi.
- **Solo 3 seed di selezione e solo l'incrocio.** Fusione di corsie, convoglio e seed di valutazione finale mai visti (22000+) non sono stati eseguiti per il v3+t18r.
- **Il seed 21005 ha solo esperto e v3+t18r.** Non c'è un confronto con v3 e v3+t18c sullo stesso seed, ed è stato scelto perché affollato, quindi non è rappresentativo dei seed nominali.
- **Il tempo perso del v3 è favorito dalle collisioni**, e quello del v3+t18r su 21000 è in parte dell'esperto (22 % delle decisioni).
