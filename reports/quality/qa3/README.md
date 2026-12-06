# Dataset qa 3.0.0: correzione delle carenze del modello v3 su S2 e T5

Il modello v3 (Phi-3-mini, `models/phi3_cot_v3_round_00`) è stato addestrato su `data/qa2` (qa 2.0.0). Sul
benchmark di dominio è rimasto vicino al caso su due tipi non addestrati:

- **S2** (da che lato arriva un altro veicolo all'incrocio): 0,22;
- **T5** (entrerai nell'incrocio entro 3 s?): 0,527.

Questa versione del dataset aggiunge le procedure che mancavano e lascia invariato tutto il resto. Le domande
nuove insegnano a ricavare la risposta, non la risposta.

| documento | contenuto |
|---|---|
| `README.md` (questo) | modifiche, file, statistiche comparative, problemi aperti |
| `s2.md` | diagnosi e correzione di S2 |
| `t5.md` | diagnosi e correzione di T5, regole di determinabilità e loro precisione |
| `validation.md`, `validation.json` | esito dei controlli automatici (generato da `scripts/validate_qa.py`) |

## In breve

| | qa 2.0.0 (`data/qa2`) | qa 3.0.0 (`data/qa3`) |
|---|---|---|
| righe train / val | 9065 / 905 | 11058 / 1088 |
| righe di qa2 conservate byte per byte | | 9065/9065 e 905/905 |
| domande con risposta destra/sinistra/di fronte | 0 | 720 train (P8, P9) |
| domande sulla raggiungibilità di un punto entro H s | 0 (P6 solo 3 s, a fasce) | 480 train (P10), H = 2-5 s |
| domande sull'ingresso effettivo nell'incrocio | 0 | 480 train (P11), solo se determinato dal prompt |
| coppie di contrasto (stessa scena, domanda diversa) | 0 | 313 (158 P9/P2, 155 P11/P10) train |
| errori nei controlli indipendenti | 0 errori di formato | 0 errori di formato e 0 errori di ricalcolo |

## Cosa è stato fatto

1. **Backup.** `data/qa2` è stato copiato in `data/backup/qa2_2.0.0/` prima di qualsiasi modifica. Il file
   `LEGGIMI.txt` registra data e hash.

   | file | md5 (uguale in `data/qa2` e nel backup) |
   |---|---|
   | `train.jsonl` | `4be97a496eba1864e97e2e39869a5a96` |
   | `val.jsonl` | `a55ae9a157a88c578f53ff85e259cb86` |
   | `manifest.json` | `4d63e187ca2baf6a5729953bc2e47126` |

   `data/qa2` non è stato toccato. Uno stesso build di qa2 con il codice nuovo produce file identici (md5 uguali),
   quindi `dvc repro qa2` resta riproducibile.
2. **Analisi sistematica di qa2.** Le lacune trovate sono la causa degli errori del v3. Il dettaglio è in `s2.md`
   e `t5.md`.
   - nessuna risposta è un lato;
   - P2 si risolve leggendo l'id del veicolo (577 su 600);
   - P6 chiede solo "quanta strada in 3 s", a fasce, senza mai confrontarla con una distanza;
   - nessuna domanda distingue "entrare" da "attraversare".
3. **Quattro nuovi tipi di domanda e le coppie di contrasto** (`src/dataset/qa.py`, versione 3.0.0):

   | tipo | domanda | procedura insegnata |
   |---|---|---|
   | P8 | il braccio X è alla mia destra, sinistra o di fronte? | braccio → lato (l'inverso di P1) |
   | P9 | da che lato arriva il veicolo V? | il mio braccio da `Context: origin=`, il suo dal campo `origin` del messaggio V2V, poi la rotazione (S2 completa) |
   | P10 | raggiungo la fine della corsia entro H s? | spazio in H s con l'accelerazione attuale, fermandosi a velocità zero, confrontato con la distanza |
   | P11 | entrerò davvero nell'incrocio entro H s? | cinematica e protocollo (impegno, coda, precedenza, distanza di arresto), solo dove il prompt lo determina |
   | P2-ct, P10-ct | la stessa scena di una P9 o P11 | "da quale braccio" contro "da quale lato"; "raggiungo" contro "entro" |

4. **Validazione automatica e indipendente** (`scripts/validate_qa.py`). Ricalcola ogni etichetta dal **testo**
   del prompt, senza usare il codice che le ha generate. Lo stesso script confronta qa3 con il backup di qa2,
   controlla split, contaminazione, duplicati, distribuzioni e scorciatoie, e misura la determinabilità di T5.
5. **Verifica avversariale.** Tre revisori indipendenti hanno cercato difetti nel dataset costruito: uno su S2,
   uno su T5, uno sulla conformità ai requisiti. Le correzioni che ne sono seguite sono in fondo a questa pagina.

## File creati o modificati

| file | stato | perché |
|---|---|---|
| `src/dataset/qa.py` | modificato | P8-P11, contrasti, id neutri, regole di determinabilità (`entry_evidence`), selezione bilanciata; i generatori dei tipi di qa2 e i loro flussi casuali non sono cambiati |
| `scripts/build_qa.py` | modificato | passa al build `counts` e `contrast_share` della sezione `qa3` (compatibile con `qa`/`qa2`) |
| `configs/dataset.yaml` | modificato | nuova sezione `qa3`; le sezioni esistenti sono invariate |
| `configs/training_phi3_v4.yaml` | nuovo | addestramento v4: identico al v3 salvo `data/qa3/train.jsonl` al posto di qa2 |
| `dvc.yaml` | modificato | stage `qa3` (dipendenze complete del build) e stage `train_phi3_v4` congelato (`frozen: true`) |
| `scripts/validate_qa.py` | nuovo | controlli ripetibili: `python scripts/validate_qa.py --determinability` |
| `tests/test_qa.py` | modificato | 13 funzioni di test nuove per la versione 3.0.0 (53 casi nel file, tutti verdi) |
| `README.md` (radice) | modificato | comandi e output di qa3 |
| `reports/quality/qa3/*` | nuovi | questo report, `s2.md`, `t5.md`, `validation.md`, `validation.json` |
| `data/qa3/` | nuovo (DVC, non in git) | il dataset |
| `data/backup/qa2_2.0.0/` | nuovo (non in git) | backup del dataset originale |

Non sono stati modificati: il benchmark (`data/benchmarks`), gli split (`data/splits`), gli episodi grezzi
(`data/raw`), i generatori del benchmark e il codice di addestramento. Gli hash DVC del benchmark e degli split
coincidono con `dvc.lock`.

**Compatibilità con il training.** Le righe hanno la stessa forma di qa2 (system, user, assistant, con
`<reasoning>` a passi etichettati e `<answer>`). `configs/training_phi3_v4.yaml` si carica con
`load_training_config`, e `src/training/data.py` legge tutte le righe di qa3. Il build scarta le domande con un prompt oltre
`max_prompt_tokens` (3072 token del tokenizer di Phi-3), sotto il `max_length` di 4096 dell'addestramento.

**Riproducibilità di qa e qa2 (verificata il 2026-12-05).** `src/dataset/qa.py` è condiviso, quindi DVC vedrà
cambiati anche gli stage `qa` e `qa2`. I loro output però si riproducono byte per byte: ricostruiti da zero con il
codice nuovo (`build_qa.py --section qa` e `--section qa2` in una cartella temporanea), `train.jsonl` e `val.jsonl`
hanno gli stessi md5 di `data/qa` (ec0c88ad…, ceff7bfe…) e di `data/qa2` (4be97a49…, a55ae9a1…).

## Statistiche comparative

Righe per tipo, train (val tra parentesi):

| tipo | qa2 | qa3 |
|---|---|---|
| S1, S3, T1, T2, P1, P3-P7 | invariati | invariati |
| P2 | 600 (60) | 758 (76) (contrasti P9→P2 compresi) |
| P8 | 0 | 240 (24) |
| P9 | 0 | 480 (48) |
| P10 | 0 | 635 (47) (originali 480 (32) più i contrasti P11→P10) |
| P11 | 0 | 480 (48) |

Bilanciamento delle righe nuove (train):

- **P8 / P9:** 20 / 40 righe per ciascuna delle 12 combinazioni braccio proprio × lato; destra, sinistra e di
  fronte un terzo ciascuna;
- **P9:** 281 sulla corsia d'ingresso, 199 nell'incrocio o in uscita; 168 con un id che non nomina il braccio (`-nid` o `ag_sync_*`/`ag_emergency*`);
- **P10:** 15 righe per ognuna delle 32 classi risposta × regime × orizzonte;
- **P11:** 240 sì e 240 no, sette classi per regola (tabella in `t5.md`); ogni classe distribuita su fasce di
  distanza × margine; lo stesso veicolo al massimo due volte, ad almeno 2 s di distanza;
- **formulazioni:** 4 o 5 per tipo, tutte diverse da quelle del benchmark (Jaccard massimo con S2/T5: 0,40);
  ordine delle opzioni casuale.

Le distribuzioni complete e i conteggi di val sono in `validation.md`.

## Esito dei controlli (`validation.md`)

| controllo | train | val |
|---|---|---|
| righe di qa2 identiche byte per byte | 9065/9065 | 905/905 |
| episodi fuori dallo split o di test, scene del benchmark riusate | 0 | 0 |
| errori di formato (tutte le righe) | 0 | 0 |
| errori nel ricalcolo indipendente delle righe nuove | 0 | 0 |
| righe identiche, o con prompt e risposta identici | 0 | 0 |
| righe nuove uguali a meno dei numeri | 2 | 0 |
| domande identiche a quelle del benchmark | 0 | 0 |

Che cosa ricalcola il validatore, senza usare `src/dataset/qa.py`:

- **P8, P9.** Il lato con una geometria propria, cioè i rilevamenti dei bracci a partire dalla direzione di
  marcia, senza la tabella dei bracci. Il braccio dell'altro veicolo viene riletto dal messaggio stampato.
- **P10.** Lo spazio con un'integrazione numerica del moto.
- **P11.** Le cinque regole reimplementate sul testo, compresa la precedenza del protocollo, e l'ingresso
  osservato ricalcolato dall'episodio grezzo.
- **Contrasti.** Ogni coppia ha la stessa scena e una risposta di tipo diverso.

## Requisiti del compito e come sono stati rispettati

| requisito | come |
|---|---|
| originali intatti, backup | `data/qa2` invariato; copia in `data/backup/qa2_2.0.0` con md5 verificati |
| nuova versione con le convenzioni del progetto | `data/qa3`, sezione `qa3`, versione 3.0.0, stage DVC `qa3`, config `training_phi3_v4.yaml` |
| test set non modificato, niente contaminazione | solo episodi di train e val; tutte le varianti di una scena (contrasti, id neutri) restano nello split della scena; 0 scene del benchmark |
| nessuna convenzione inventata | bracci e lati dalla tabella `RIGHT_OF` della policy e da `s2_side`; soglie dalla policy (`CLAIM_TTL`, `ETA_MARGIN`, `STARVATION_WAIT`, `MAX_DECEL`) |
| semantica delle etichette invariata | S2 e il lato dal braccio d'origine; per T5 l'ingresso osservato (raggiungibilità cinematica separata in P10) |
| nessuna informazione futura negli input | ogni prompt è `render_prompt` del record al momento della domanda; il futuro serve solo come etichetta e filtro |
| nessun esempio irrisolvibile | P11 solo dove una regola sui campi stampati determina la risposta e coincide con l'osservazione; le scene indeterminate (38-52%) restano fuori e sono segnalate |
| stesso braccio | escluso, come in S2: nessun lato viene attribuito arbitrariamente |
| niente crescita inutile | +1993 righe in train (+22%), quote fisse per classe, nessun duplicato |

## Correzioni nate dalla verifica avversariale

| difetto segnalato | correzione |
|---|---|
| P11: il sì coincideva con `committed=true` | aggiunta la regola free (sì senza impegno), precisione 1,0 a 3 s |
| P9: nel primo build l'id nominava il braccio in 474 righe su 480 | id neutri in un terzo delle scene; contrasti P2 presi prima da quelle (155 su 158 in train) |
| P9 al presente per veicoli già oltre la linea | formulazioni ancorate al braccio d'ingresso; il ragionamento dichiara il riferimento |
| P10: l'orizzonte prediceva la risposta | classi risposta × regime × orizzonte |
| P10: arrotondamenti e tempi di arresto pari all'orizzonte | valori come stampati (`shown`, arrotondamento half-up); casi limite esclusi |
| P11: il margine cinematico bastava (0,99) per il tetto di 2 m su yield | tetto a 5 m, misurato (precisione ≥ 0,975); più classi "raggiungibile ma non entra": 0,99 → 0,956, ancora alto per la ragione strutturale del punto 3 dei problemi aperti |
| P11: sotto i 10 m tutte le risposte erano sì | selezione per fasce di distanza × margine |
| precedenza: ETA a 1 decimale, attese arrotondate a pari | spiegazione con i valori stampati e il confronto per esteso |
| distanza di arresto stampata uguale alla distanza | confronto sui valori stampati con 2 decimali |
| coppie quasi identiche dello stesso veicolo | al massimo due scene per veicolo in P11, ad almeno 2 s |
| dipendenze DVC incomplete | aggiunti i moduli importati dal build e i parametri `build` |
| manifest che dichiarava S2/T5 held-out | aggiunti `procedure_trained` e `held_out_untrained` |

## Problemi aperti (non risolti, misurati)

1. **S2 e T5 non sono più tipi held-out.** P9 e P11 insegnano le loro procedure su scene e formulazioni diverse.
   Nel v4 i loro punteggi misurano una procedura addestrata applicata a episodi mai visti, non il trasferimento.
   Il trasferimento resta misurato da S4, T3 e T4.
2. **`src/benchmark/scoring.py`** ha `QA_TRAIN_TYPES = ("S1", "S3", "T1", "T2")`, quindi il gruppo
   `training:held_out` del v4 mescolerà S2/T5 con S4/T3/T4. Non l'ho modificato (è un componente del benchmark):
   nel confronto del v4 vanno letti per tipo, oppure va aggiunto un gruppo apposito.
3. **Gli indizi del benchmark stesso.**
   - **S2.** In tutte le 150 domande l'id del veicolo contiene il braccio, quindi chi legge l'id ottiene 1,0.
     Un buon punteggio S2 del v4 da solo non dimostra la procedura: bisogna controllare nel ragionamento che il
     braccio venga dal campo `origin`.
   - **T5.** In P11 restano segnalati alcuni indizi singoli (train / val / benchmark): distanza di arresto
     1,0 / 1,0 / 0,713; d/(v·H) 0,992 / 0,979 / 0,71; margine 0,956 / 0,917 / 0,727; `committed` 0,779 / 0,771 /
     0,633; distanza 0,777 / 0,708 / 0,707. Sono approssimazioni della stessa cosa, la zona di impegno. Su P10,
     d/(v·H) = 0,83 è l'approssimazione a velocità costante del calcolo che P10 insegna.
     In P11 la distanza di arresto separa sì e no in modo perfetto. È il protocollo: nel pool non esiste
     una scena determinabile che lo contraddica. Sul benchmark lo stesso indizio vale 0,713. Regole più
     cinematica arrivano a 0,68-0,72; le regole decidono 46 domande su 150, tutte giuste.
   - **Come valutare.** Il v4 va valutato su T5 separatamente sulle 46 domande determinate e sulle 104
     indeterminate, controllando che il ragionamento citi la regola (`t5.md`).
4. **Le scene T5 indeterminate** (38-52% delle candidate) non hanno esempi, per scelta. Sono anche le scene in cui
   il benchmark è più difficile.
5. **Effetto di selezione.** Le poche scene in cui una regola sbaglia sono escluse. La precisione è ≥ 0,975 per
   tutte le regole, tranne free a 2 s (0,956 in train, 0,846 in test su 13 scene).
6. **Unità di misura.** Il prompt stampa solo m, m/s e m/s². Esempi in km/h avrebbero introdotto una convenzione
   che il modello non vede mai, quindi non ci sono.
7. **Attraversamento e uscita** non hanno esempi etichettati, perché dai campi stampati non si determinano. La
   distinzione da "entrare" è insegnata con la riformulazione e con le coppie P10/P11.
8. **Corsie nei sensori.** Nelle scene con id neutri, circa un quarto delle volte il veicolo chiesto compare tra
   i sensori su una corsia `in_<braccio>_k`. È un'informazione fisica legittima, sempre concorde con il
   messaggio, e non è stata mascherata.
9. **Val P10** ha 32 originali invece dei 48 richiesti: la quota per classe arrotonda per difetto (48 // 32 = 1).
   Train non ne risente (480 // 32 = 15).
10. **Stato:** il v4 è stato addestrato su qa3 (`configs/training_phi3_v4.yaml`, 1 epoca, circa 12 h e mezza);
    i risultati sono in `reports/benchmark/phi3_cot_v4` e in [phi3_v4.md](../../../docs/addestramento/phi3_v4.md).

## Come riprodurre

```powershell
python scripts\build_qa.py --section qa3                       # ~15 min
python scripts\validate_qa.py --new data\qa3 --old data\backup\qa2_2.0.0 --determinability
python -m pytest tests\test_qa.py
```
