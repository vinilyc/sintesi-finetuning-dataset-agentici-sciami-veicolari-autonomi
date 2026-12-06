# Phi-3-mini v3: imparare le operazioni di base e comporle

> Obiettivo O5 della proposta. Codice: `src/dataset/qa.py` (primitive e domande riformulate),
> `scripts/build_qa.py --section qa2`, `configs/dataset.yaml` (sezione `qa2`), `configs/training_phi3_v3.yaml`.
> Dati: `data/qa2` (stage DVC `qa2`). Il v2 è descritto in [phi3_v2.md](phi3_v2.md), il benchmark in
> [benchmark.md](benchmark.md), il v4 in [phi3_v4.md](phi3_v4.md). Le 12.000 decisioni del v3 vengono dal dataset 1.7.0,
> ora in `data/backup/processed_1.7.0`: lo stage `train_phi3_v3` è congelato.

## 1. Il problema del v2

Sui tipi di domanda addestrati il v2 risponde bene (S1, S3, T1, T2: 0,98). Sui cinque tipi esclusi
dall'addestramento il risultato si divide in due.

**Sopra il caso (con McNemar) su T3 e T4**, che si risolvono con operazioni già viste: leggere un valore e
confrontarlo (T3: 0,653), proiettare una distanza (T4: 0,627).

**Al livello del caso su S2, S4 e T5.** Le matrici di confusione mostrano che la risposta non dipende da quella
giusta.
- **S2.** Quando la risposta giusta è "destra", il v2 risponde "sinistra" 13 volte e "destra" 8.
- **S4.** Risponde "no" 43 volte quando è no e 42 volte quando è sì.
- **T5.** Risponde "sì" 128 volte su 150.

Le risposte mostrano due modi di sbagliare.

1. **Ricade nel ragionamento di guida.** Davanti a una domanda nuova scrive il ragionamento di una decisione
   ("Risk is none ... Decision: maintain_speed") e poi sceglie un'opzione a caso. Il compito più frequente
   nei dati (12.000 decisioni contro 4.000 domande) prende il sopravvento quando la domanda non somiglia a
   nessuna di quelle viste.
2. **Applica il procedimento di un altro tipo.** In S4 il ragionamento è giusto: "81.8 m >= safe gap 16.9 m".
   La conclusione però è "the answer is no", perché in T1 "non sotto il gap sicuro" porta a "no". In T5 calcola
   distanza / velocità anche da fermo: 1.4 / 0.0 = 14 s.

Nei dati mancano le **operazioni elementari** che quei tipi compongono:
- da quale braccio arriva un veicolo e quale braccio sta alla mia destra (S2);
- in quale corsia sta un veicolo (S4);
- quanta strada faccio in 3 s con la mia accelerazione (T5).

Nel ragionamento di guida queste operazioni compaiono solo come conclusioni già fatte.

## 2. Le due modifiche (domande 2.0.0)

### 2.1 Primitive: le operazioni di base, una alla volta

Sette nuovi tipi di domanda, solo per l'addestramento. Ognuno chiede **un'operazione** su una scena degli
episodi di train, con il calcolo scritto nel ragionamento.

| Primitiva | Domanda (una delle tre formulazioni) | Operazione | Serve a |
|---|---|---|---|
| P1 | "Coming from arm E, which arm lies on your right?" | ordine orario N, E, S, W: destra = braccio precedente, sinistra = successivo | S2 |
| P2 | "From which arm does ag_x approach?" | leggere `origin` nel messaggio V2V | S2 |
| P3 | "Which of ag_a and ag_b announced the smaller ETA?" | leggere e confrontare due ETA | T3 |
| P4 | "Is ag_x in your lane, in the left lane or in the right lane?" | relazione `left_follow` → corsia di sinistra, dietro | S4 |
| P5 | "Are all of these vehicles beyond their safe gap?" | "sì" solo se **tutti** sono oltre il gap sicuro | S4 |
| P6 | "How far will you travel in 3 s at your acceleration?" | d = v·3 + ½·a·3², oppure v²/(2|a|) se mi fermo prima | T5 |
| P7 | "Is the distance to ag_x shrinking or growing?" | segno della velocità di avvicinamento | T4 |

Esempio (P1), con la domanda "You approach the intersection from arm E. Which arm is on your right?":
```
[observe] Asked: the arm on my right when I approach from E.
[observe] I approach from E (Context: origin=E).
[assess_risk] Arms in clockwise order: N, E, S, W. Coming from E, my right is the arm before E (N), my left the arm after it (S), the opposite arm is W.
[decide] On my right: N.
<answer>{"answer": "N"}</answer>
```

**I tipi esclusi restano esclusi.** S2, S4, T3, T4 e T5 non entrano mai nell'addestramento: `build` rifiuta di
generarli (`ValueError`, test `test_build_refuses_held_out_types`). Ogni tipo escluso è una **composizione**
di primitive. Per esempio S2 = P2 (da dove arriva) + P1 (che lato è quel braccio per me). Il test
`test_side_map_agrees_with_the_benchmark_geometry` verifica che la composizione dia esattamente la risposta del
benchmark.

Così il benchmark misura una capacità precisa: **applicare le basi apprese a domande mai viste**. Se il v3
migliora su S2, S4 e T5 senza averle mai viste, ha imparato le operazioni e le compone. Se no, ha imparato
solo le domande.

### 2.2 Prima la domanda, poi il procedimento

Ogni risposta, anche dei tipi S1, S3, T1 e T2, si apre con il criterio della domanda in parole semplici:
```
[observe] Asked: whether every listed vehicle is farther than its safe gap (yes only if all of them are).
```
Il primo passo del ragionamento dipende così dalla domanda e non dal tipo di scena. È il punto in cui il v2
"sceglieva" il ragionamento di guida. La riga lega anche il significato di "sì" e "no" alla domanda (il
difetto di S4).

## 3. Dati e addestramento

- **Domande 2.0.0** (`data/qa2`):
  - S1, S3, T1 e T2 sono le stesse domande della 1.0.0, con lo stesso seme e la riga "Asked" in più;
  - 600 domande per primitiva, con le risposte bilanciate;
  - la 1.0.0 resta in `data/qa`, così il v2 resta riproducibile;
  - verifica: rigenerando con il nuovo codice lo split di validazione della 1.0.0 si ottiene lo stesso file
    (md5 identico).
- **Addestramento** (`configs/training_phi3_v3.yaml`):
  - stesse 12.000 decisioni del v2 (stesso sottoinsieme con seme 42);
  - stesse impostazioni LoRA e stessa precisione bf16;
  - cambia solo l'insieme di domande, per cui la differenza fra v3 e v2 si può attribuire alle domande.

## 4. Come si valuta

Gli stessi tre strumenti del v2, sugli stessi item:
1. **benchmark di dominio**, con McNemar v3 contro v2 per ogni tipo. Il risultato che conta è sui tipi esclusi;
   per S2, S4 e T5 servono anche le matrici di confusione, per verificare che la risposta dipenda da quella
   giusta;
2. **manovre** sui 600 campioni fissi: il v3 non deve peggiorare rispetto al v2;
3. **closed loop** all'incrocio: expert, r0, v2 e v3 sugli stessi 5 episodi.
