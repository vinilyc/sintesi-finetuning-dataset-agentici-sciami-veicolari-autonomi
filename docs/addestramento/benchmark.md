# Benchmark di ragionamento spaziale e temporale

> Obiettivo O5 della proposta: "valutare le performance su benchmark di ragionamento spaziale/temporale".
> Codice: `src/benchmark/` (`questions.py` genera le domande, `scoring.py` valuta le risposte),
> script: `scripts/{build_benchmark,eval_benchmark,compare_benchmark}.py`, parametri: `configs/benchmark.yaml`,
> stage DVC `benchmark`, dati: `data/benchmarks/domain/` (`questions.jsonl`, `manifest.json`).

## 1. Due parti, due domande

| Parte | Domanda a cui risponde |
| --- | --- |
| **Dominio** (scene degli episodi di test) | Il fine-tuning migliora il ragionamento spaziale e temporale nelle scene di guida cooperativa? |
| **Pubblica** (StepGame, Test of Time) | Il fine-tuning conserva, o peggiora, il ragionamento generale fuori dal dominio? |

Questo documento descrive la parte di dominio. La parte pubblica sarà aggiunta dopo la verifica di
licenze e dimensioni dei due dataset.

## 2. Formato: percezione → ragionamento → azione

Il modello risponde con lo stesso Chain-of-Thought degli esempi di addestramento (`data/processed/cot`).
Lo schema dell'agente (O2) si ritrova nei tipi dei passi:

| Fase | Passi | Ruolo |
| --- | --- | --- |
| Percezione | `[observe]`, `[recall]` | i fatti della scena e della memoria che servono alla domanda |
| Ragionamento | `[assess_risk]`, `[infer_intent]`, `[communicate]`, `[consider_options]` | confronti, calcoli, intenzioni degli altri |
| Azione | `[decide]` + blocco finale | la conclusione: `<answer>{"answer": ...}</answer>` (nelle decisioni di guida `<decision>{...}</decision>`) |

Ogni domanda mostra la scena **identica** al prompt di addestramento (`render_prompt`: stato, strada,
sensori, inbox V2V, memoria) e, al posto della richiesta della manovra, una domanda con le opzioni ammesse.
Il prompt di sistema è quello di addestramento, senza la frase sulla scelta della manovra.

## 3. Domande

Gli episodi di test (31: 11 incrocio, 10 fusione, 10 convoglio) non entrano mai nell'addestramento.
La risposta corretta è calcolata dal codice **sugli stessi valori arrotondati che il prompt mostra**,
così ogni domanda si può verificare a mano leggendo il suo testo.

| Tipo | Dimensione | Domanda | Risposta corretta | Scenari |
| --- | --- | --- | --- | --- |
| S1 | spaziale | Quale veicolo rilevato è il più vicino? | minimo gap (o distanza) stampato; esclusi i casi con meno di 6 m (una lunghezza d'auto) di distacco dal secondo | tutti |
| S2 | spaziale | Il veicolo X arriva da destra, da sinistra o dal braccio opposto? | braccio di X (dal suo messaggio V2V) rispetto al braccio di ingresso dell'ego; stessa tabella `RIGHT_OF` della policy (precedenza a destra) | incrocio |
| S3 | spaziale | Quanti veicoli sono più vicini del loro gap di sicurezza? | conteggio di gap < gap sicuro sulle righe dei sensori (0, 1, 2, 3+) | tutti |
| S4 | spaziale | C'è spazio per cambiare corsia a sinistra/destra? | tutti i veicoli rilevati in quella corsia (davanti e dietro) oltre il loro gap sicuro | fusione, convoglio |
| T1 | temporale | A velocità costanti, tra 3 s il gap dal veicolo davanti sarà sotto il gap sicuro? | gap − 3 s × velocità di avvicinamento < gap sicuro | tutti |
| T2 | temporale | Quanto manca all'incrocio / alla fine della corsia? | distanza / velocità, in fasce < 5, 5–10, 10–20, > 20 s | incrocio, fusione |
| T3 | temporale | Arrivi prima tu all'incrocio o X? | proprio tempo (distanza / velocità) contro l'ETA annunciata da X nel messaggio V2V | incrocio |
| T4 | temporale (simulazione) | Tra 3 s il gap dal veicolo davanti sarà minore o maggiore? | gap osservato nella traccia SUMO 3 s dopo | tutti |
| T5 | temporale (simulazione) | Entrerai nell'incrocio entro 3 s? | presenza nell'incrocio nella traccia SUMO entro 3 s | incrocio |

Il prompt riporta già il TTC dei veicoli che si avvicinano. Una domanda sul TTC sarebbe quindi una
semplice lettura, e T1 chiede invece una previsione cinematica che richiede un calcolo.

**Due blocchi.** S1–S4 e T1–T3 (`context`) hanno la risposta nella scena. T4 e T5 (`simulation`) chiedono di
prevedere cosa succede davvero nell'episodio. La risposta dipende anche dalle scelte degli altri veicoli,
quindi sono più difficili e vanno lette separatamente.

**Controlli contro risposte ambigue o banali.**
- Esclusi i quasi-pareggi, con un margine per ogni tipo: 6 m per S1; 0,3 m tra gap e gap sicuro per S3 e S4;
  0,5 m per T1; 0,3 s dai confini delle fasce per T2; 1,5 s per T3; 1 m di variazione per T4.
- Classi di risposta bilanciate (150 domande per tipo divise in parti uguali tra le risposte possibili):
  rispondere sempre la stessa opzione non premia. Fanno eccezione S1, che ha come opzioni gli ID dei veicoli,
  e T3, dove "me" e "l'altro" sono bilanciati.
- Al massimo una domanda per stato (agente, istante) in tutto il benchmark e al massimo 2 per veicolo e tipo
  nello stesso episodio: niente fotogrammi quasi identici.
- Campionamento a turno sugli episodi, con seed fisso (42).
- Solo scene il cui prompt sta in 3.072 token di Phi-3 (contesto di 4.096 meno 1.024 token di risposta).

**Versione 1.0.0**: 1.346 domande (S3 e T2: 148, cioè 37 per ciascuna delle 4 classi), tratte da 10.000–44.000
candidati per tipo, dai 31 episodi di test. Prompt da 1.056 token di mediana, 3.063 al massimo.

**Categoria A (azione).** La scelta della manovra sulle 600 scene fisse della valutazione open-loop
(`subsample(test, 600, seed=0)`, le stesse usate per i modelli Qwen), nel formato CoT. Di queste, 42
(tutte incroci congestionati) superano i 3.072 token di prompt di Phi-3-mini-4k. Sono riportate in due modi:
come risposte non valide sul totale, e a parte l'accuratezza sulle 558 che rientrano nel contesto.

## 4. Metriche

| Metrica | Definizione |
| --- | --- |
| Accuratezza | risposta in `<answer>` uguale all'opzione corretta; intervallo di Wilson al 95% |
| Tasso di parsing | risposte con un'opzione valida (cercata in `<answer>`, poi in `<decision>`, poi come JSON libero) |
| Struttura P-R-A | passi tutti tipizzati, il primo di percezione, l'ultimo `decide`, risposta nel blocco richiesto; i passi sono riconosciuti anche scritti come `observe: ...` o `- observe: ...` (così scrive Phi-3 non addestrato) |
| Formato esatto | struttura P-R-A e, in più, la sintassi addestrata `[observe] ...` su tutti i passi |
| Fedeltà della percezione | quota dei numeri citati nei passi `[observe]`/`[recall]` presenti nella scena, con l'arrotondamento usato dal modello o convertiti in km/h |
| Veicoli inesistenti | quota di risposte che citano nella percezione un veicolo assente dalla scena |

La fedeltà misura il *radicamento* nei fatti (assenza di allucinazioni), non la correttezza dei calcoli.
È approssimata: un numero calcolato e scritto in un passo di percezione conta come non presente.

**Confronto tra modelli.** Base e fine-tunato rispondono alle stesse domande. Il test di McNemar esatto
sulle coppie discordanti (domande giuste per uno solo dei due) dice se la differenza di accuratezza è
significativa. Lo stesso principio "appaiato" è usato dal gate del ciclo di auto-miglioramento.

## 5. Esecuzione

```bash
python scripts/build_benchmark.py                       # domande (stage DVC: dvc repro benchmark)
python scripts/eval_benchmark.py --model-config configs/training_phi3.yaml --label phi3_base
python scripts/eval_benchmark.py --model-config configs/training_phi3.yaml \
    --adapter models/phi3_cot_round_00/adapter --label phi3_cot_r0
python scripts/compare_benchmark.py reports/benchmark/phi3_base reports/benchmark/phi3_cot_r0
```

Le risposte sono salvate ogni 64 domande in `reports/benchmark/<label>/responses.jsonl`: un'esecuzione
interrotta riprende da dove si era fermata. La cache K/V statica di Phi-3-mini (32 teste K/V, nessuna
condivisione) occupa ~1,6 GB per sequenza a 4.096 token. Batch 8 richiede ~13 GB oltre ai ~2,3 GB del
modello a 4 bit; sulla RTX 3070 da 8 GB si usa `--max-batch 1` o `2`.

## 6. Limiti

- **Contesto di Phi-3-mini-4k.** Le scene più congestionate dell'incrocio, insieme a un ragionamento
  completo, superano i 4.096 token. Nel benchmark sono escluse dalle domande e contate a parte nella
  categoria A. Lo stesso limite vale per l'agente in simulazione (O6).
- **S3 e S4** sono soprattutto confronti tra due numeri presenti nella scena: misurano se il modello legge
  e confronta correttamente i dati dei sensori, non ragionamenti lunghi.
- **T4 e T5** dipendono dalla dinamica simulata, compreso il rumore dei sensori (σ = 0,2 m sulle
  posizioni, da cui il margine di 1 m).
- **Domande in inglese**, come il dataset. I due modelli confrontati vedono gli stessi testi.
