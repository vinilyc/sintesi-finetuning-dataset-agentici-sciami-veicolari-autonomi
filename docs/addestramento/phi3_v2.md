# Phi-3-mini: dagli errori del round 0 al fine-tuning v2

> Obiettivo O5 della proposta. Codice: `src/agents/reasoning.py` e `src/agents/policies/` (testo del ragionamento),
> `src/dataset/qa.py` e `scripts/build_qa.py` (domande di addestramento), `configs/training_phi3_v2.yaml`.
> Dataset 1.7.0, stage DVC `generate`, `build` e `qa`. Dalla 1.8.0 i dati del v2 sono in
> `data/backup/processed_1.7.0` e lo stage `train_phi3_v2` è congelato. Il v3 è descritto in [phi3_v3.md](phi3_v3.md),
> il v4 in [phi3_v4.md](phi3_v4.md).

## 1. Gli errori del round 0

Il round 0 (`models/phi3_cot_round_00`, `configs/training_phi3.yaml`) ha imparato il formato del ragionamento
(94% di risposte con la sintassi `[observe] ...` contro lo 0% del modello base). Ha però mostrato due errori.

**1. Risponde a una domanda con una decisione di guida.** Con la scena di guida e, al posto della richiesta della
manovra, una domanda del benchmark ("quale veicolo è il più vicino?"), il modello ripete il ragionamento di guida
e risponde `{"answer": "stop"}`. Il 20% delle prime 128 risposte non contiene un'opzione valida. Le altre spesso
nominano il veicolo che il ragionamento di guida aveva citato, senza confrontare le distanze. Sulle stesse domande
il modello base fa meglio (66% contro 50%).

Ci sono tre cause.
- **Un solo compito.** Tutti i 16.000 esempi erano scena → manovra.
- **Conclusioni senza conti.** Ad esempio `Risk is low: TTC 5.5s`: il TTC è già nel prompt e "low" è
  un'etichetta, perché la soglia che porta a "low" non è scritta.
- **Utilità costanti.** `Options and utilities: proceed (infeasible)=9, stop=7, yield=6`: i numeri sono priorità
  fisse delle regole dell'esperto e non si ricavano dalla scena. Si possono solo memorizzare.

La loss finale (0,13) è bassa proprio perché quasi tutti i token sono ripetitivi. Il modello abbassa la loss
imitando la forma, senza imparare le operazioni.

**2. Ciclo sulle liste lunghe di veicoli.** Negli incroci congestionati il ragionamento elenca i veicoli con
precedenza ("finché ag_E_3, ag_S_3, …"). Con la decodifica greedy, dentro una lista lunga il nome successivo più
probabile è un altro nome simile. Il modello ripete e inventa veicoli fino al limite di 1.024 token, e la risposta
resta senza blocco finale. Nei dati di addestramento 71 righe `[decide]` elencavano da 8 a 12 veicoli.

## 2. Dataset 1.7.0: il ragionamento mostra i conti

Il testo del ragionamento è scritto dalle policy esperte nel punto in cui calcolano la decisione. Lì sono
disponibili tutti i valori, e il testo resta *fedele* alla decisione.

| Prima (1.6.0) | Ora (1.7.0) |
| --- | --- |
| `Risk is low: TTC 5.6s with ag_E_3 (...)` | `... TTC 5.6s with ag_E_3 (...), between 5 and 8 s` |
| `Gap to ag_N_1 (5.5 m) is below my safe gap; slow down.` | `[assess_risk] Gap to ag_main_8: 29.8 m < safe gap 42.1 m.` e `slow down to 25.1 - 0.5 = 24.6 m/s` |
| `Closing on ag_S_2 (...): adapt my speed.` | `target speed = its speed + (gap - safe gap) / 4 s = 0.0 + (5.5 - 2.0) / 4 = 0.9 m/s` e `My speed 13.3 m/s is 1.2 m/s below the target (more than the 1 m/s band)` |
| `ag_E_3 goes before me: it arrives first` | `... it arrives first (its ETA 1.0s, mine 2.0s: more than 1s earlier)` |
| `we arrive together and it comes from my right` | `we arrive together (its ETA 1.0s, mine 0.7s: within 1s) and I come from W, on its right (it comes from N)` |
| `CACC gap control: commanded acceleration +0.08 m/s^2` | `CACC law: a = 0.25 x (18.3 - 18.6) + 0.7 x (+0.2) + 0.00 = +0.08 m/s^2; target speed 27.7 + 0.08 x 1 s = 27.8 m/s` |
| `Options and utilities: proceed (infeasible)=9, stop=7, yield=6` | `Options in order of priority: proceed (not feasible), stop, yield` |
| `Wait at the stop line until ag_E_3, ag_S_3, ag_E_4, …` (fino a 12) | `... until ag_E_1, ag_N_5 and ag_E_3 have crossed` (al massimo 3 nomi, poi "and N others") |

Ogni valore citato si legge nel prompt (gap, gap sicuro, velocità, ETA nei messaggi V2V) oppure si calcola da
quei valori con la formula scritta. Così l'unico modo di predire bene il token della conclusione è fare il conto.

**Solo il testo.** Le decisioni restano identiche. 300 episodi rigenerati con gli stessi seed hanno percezioni,
azioni, messaggi, memoria ed esiti identici alla versione 1.6.0: cambia solo il ragionamento (verifica in §5).

## 3. Domande di addestramento (multi-task)

`src/dataset/qa.py` genera domande sulle scene degli episodi di **train** e di **validation**, con gli stessi
generatori del benchmark. Il benchmark resta sugli episodi di test, mai visti.

**Formato.** Il prompt di sistema è quello delle domande. Segue la scena identica a quella delle decisioni, la
domanda con le opzioni e la risposta percezione → ragionamento → azione:
```
[observe] ag_pl_2 ahead: gap 35.8 m, safe gap 26.4 m, closing at 2.49 m/s.
[assess_risk] In 3 s at constant speeds: 35.8 - 3 x 2.49 = 28.3 m, >= safe gap 26.4 m.
[decide] The gap will be not below the safe gap: no.
<answer>{"answer": "no"}</answer>
```

**Contro la memorizzazione** ci sono tre accorgimenti.
- **Tipi addestrati e tipi esclusi.** Si addestrano solo S1 (veicolo più vicino), S3 (quanti sotto il gap
  sicuro), T1 (gap tra 3 s a velocità costanti) e T2 (tempo all'incrocio o a fine corsia). S2, S4 e T3, e il
  blocco di simulazione (T4, T5), restano fuori. Se il modello impara un *procedimento* (leggere i valori giusti,
  confrontarli, calcolare), il miglioramento si trasferisce ai tipi esclusi. Se impara solo il formato delle
  risposte, no. Il benchmark riporta i due gruppi a parte (`training:trained` e `training:held_out`).
- **Parafrasi e opzioni mescolate.** Ogni tipo ha tre formulazioni, diverse da quella del benchmark, e le opzioni
  sono in ordine casuale.
- **Coppie controfattuali** (S3, T1, T2: il 30% delle domande). È la stessa scena con un solo valore cambiato (il
  gap di un veicolo, con TTC e distanza coerenti, oppure la distanza dall'incrocio), quanto basta a ribaltare la
  risposta. La domanda è la stessa e le opzioni sono nello stesso ordine. La risposta non si può indovinare dal
  tipo di scena: va letto il valore.

**Quantità.** 1.000 domande per tipo, con le risposte bilanciate, più i gemelli. In addestramento si usano
12.000 decisioni e 4.000 domande, lo stesso totale di 16.000 esempi del round 0. Il costo resta uguale e i due
modelli sono confrontabili.

## 4. Fine-tuning v2

`configs/training_phi3_v2.yaml` usa le stesse impostazioni QLoRA del round 0 (NF4, LoRA r16/α32, lr 2e-4, batch
effettivo 16, 1 epoca), con i dati 1.7.0 e il mix decisioni + domande. L'output va in
`models/phi3_cot_v2_round_00`: il round 0 resta intatto per il confronto.

## 5. Verifiche

- Test: `tests/test_qa.py` (liste corte, fasce di TTC, conti nel ragionamento, parafrasi diverse dal benchmark,
  gemelli che ribaltano la risposta, TTC coerente nel gemello, tipi addestrati ed esclusi disgiunti).
- Decisioni identiche tra 1.6.0 e 1.7.0 su tutti gli episodi rigenerati (percezione, azione, memoria, esito,
  opzioni con priorità).
- Benchmark rigenerato identico: le domande dipendono solo da percezione e tracce, non dal ragionamento.

## 6. Come si valuta

Si confrontano tre modelli sulle stesse domande e sugli stessi episodi: Phi-3 base, round 0 e v2.
- **Benchmark di dominio**, diviso in tipi addestrati ed esclusi, con il test di McNemar appaiato.
- **Closed loop in SUMO** (`scripts/final_eval.py`).

Il segno che il modello ragiona e non ha memorizzato: migliora anche sui tipi esclusi, e nelle coppie
controfattuali la risposta cambia insieme al valore.
