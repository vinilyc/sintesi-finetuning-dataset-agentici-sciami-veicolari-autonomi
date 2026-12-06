# Sintesi e fine-tuning di dataset agentici per sciami veicolari autonomi

Tesi di laurea triennale in Ingegneria Informatica.

Il progetto genera in simulazione (SUMO, con co-simulazione CARLA) tracce decisionali di veicoli autonomi connessi
che si coordinano via V2V. Ogni traccia ha la forma percezione → ragionamento → azione. Le tracce diventano un
dataset di fine-tuning validato e versionato. Su quel dataset si addestra un modello linguistico piccolo
(Phi-3-mini). Il modello si valuta su un benchmark di ragionamento spaziale e temporale, e in simulazione mentre
guida i veicoli.

Una spiegazione completa del progetto, dall'idea ai risultati, è in [docs/panoramica.md](docs/panoramica.md).

## Obiettivi della proposta e dove sono coperti

| Obiettivo | Contenuto | Codice | Documentazione |
|---|---|---|---|
| O1–O2 | modello agentivo (percezione, memoria, ragionamento, V2V) e tre scenari di sciame con edge case | `src/agents`, `src/simulation` | [modello agentivo](docs/simulazione/modello_agentivo.md), [scenari](docs/simulazione/scenari.md) |
| O3 | sintesi delle tracce, formati instruction-following e Chain-of-Thought, domande di addestramento | `src/dataset`, `scripts/generate_dataset.py`, `scripts/build_dataset.py`, `scripts/build_qa.py` | [sintesi del dataset](docs/dataset/sintesi_dataset.md) |
| O4 | metriche di qualità (completezza, consistenza, bilanciamento, realismo), schema, versionamento DVC | `src/dataset/quality.py`, `scripts/validate_dataset.py`, `dvc.yaml` | [qualità](docs/dataset/qualita.md), [report](reports/quality/report.md), [dataset 1.8.0](reports/quality/dataset_1_8/README.md) |
| O5 | fine-tuning di Phi-3-mini (LoRA) e benchmark di ragionamento spaziale/temporale | `src/training`, `src/benchmark`, `scripts/train_sft.py`, `scripts/eval_benchmark.py` | [fine-tuning](docs/addestramento/fine_tuning.md), [benchmark](docs/addestramento/benchmark.md), [Phi-3 v2](docs/addestramento/phi3_v2.md), [Phi-3 v3](docs/addestramento/phi3_v3.md), [Phi-3 v4](docs/addestramento/phi3_v4.md) |
| O6 | agente che usa il modello in simulazione, valutazione in closed loop, UML (componenti, sequenze), test, CI/CD | `src/training/controller.py`, `scripts/run_learned.py`, `scripts/final_eval.py`, `tests/`, `.github/workflows/ci.yml` | [architettura e UML](docs/uml/architettura.md) |

Il ciclo di auto-miglioramento in closed loop (DAgger, rietichettatura controfattuale), sperimentato con
Qwen2.5-0.5B sulla fusione di corsie, è un'estensione oltre la proposta. È descritto in
[fine_tuning.md](docs/addestramento/fine_tuning.md).

## Struttura

```
src/agents/               modello dati (schema.py), agente con memoria (base.py), ragionamento strutturato
src/agents/policies/      policy esperte dei tre scenari: fusione di corsie, incrocio, convoglio
src/simulation/           SUMO via TraCI, sensori, canale V2V, runner degli episodi, metriche, co-simulazione CARLA
src/simulation/scenarios/ i tre scenari e i loro edge case
src/dataset/              generazione, curation, formati, domande di addestramento, metriche e report di qualità
src/benchmark/            benchmark di dominio: domande spaziali e temporali, punteggio, test di McNemar
src/training/             fine-tuning LoRA, inferenza, controller nel simulatore, rollout, valutazione, servizio HTTP
configs/                  scenari, piano del dataset, soglie di qualità, benchmark, addestramento (un file per modello)
scripts/                  punti di ingresso a riga di comando (uno per stage della pipeline)
docs/                     documentazione per argomento: simulazione, dataset, addestramento, UML, JSON Schema
.github/workflows/         CI: test unitari e con SUMO, schema, DVC, mini-pipeline dei dati con report scaricabile
reports/                  report di qualità del dataset, dell'addestramento e del benchmark
tests/                    test unitari e di integrazione con SUMO (pytest)
dvc.yaml                  pipeline riproducibile: generate → build → validate; qa, qa2, qa3, benchmark; train_phi3_r0/v2/v3/v4
```

I dati (`data/`) e gli adapter Phi-3 (`models/`) sono versionati con DVC: `dvc.lock` ne registra gli hash. Gli
esperimenti (`runs/`) restano in locale. Nessuno di questi file è nel repository git.

## Requisiti

- Python 3.12, SUMO ≥ 1.20 con `SUMO_HOME` impostata, dipendenze in `requirements.txt`.
- Per il fine-tuning, una GPU CUDA:
  - Phi-3-mini in bf16: circa 14 GB, su una NVIDIA L40 condivisa;
  - Phi-3-mini in 4 bit (QLoRA): entra negli 8 GB di una RTX 3070.
- Per la demo 3D, CARLA 0.9.15 (`configs/paths.yaml`) e un ambiente Python 3.10 con il client della stessa
  versione:

```powershell
py -3.10 -m venv .venv-carla
.venv-carla\Scripts\pip install carla==0.9.15 lxml
```

## Uso

```powershell
.venv\Scripts\activate
dvc repro validate                                   # genera, cura e valida il dataset
python scripts\build_qa.py --section qa2             # domande di addestramento con le primitive
python scripts\build_qa.py --section qa3             # qa 3.0.0: qa2 + procedure di S2/T5 (P8-P11), per il v4
python scripts\validate_qa.py --determinability      # controlli di qa3 contro qa2 (reports/quality/qa3)
python scripts\validate_reasoning.py --old data\backup\raw_1.7.0 --new data\raw --processed data\processed `
    --config configs\training_phi3_v4.yaml --baseline data\backup\processed_1.7.0 `
    --tokenizer microsoft/Phi-3-mini-4k-instruct --out reports\quality\dataset_1_8   # dataset 1.8.0
python scripts\build_benchmark.py                    # benchmark di dominio (episodi di test)
python scripts\train_sft.py --config configs\training_phi3_v4.yaml
python scripts\eval_benchmark.py --model-config configs\training_phi3_v4.yaml `
    --adapter models\phi3_cot_v4_round_00\adapter --label phi3_cot_v4
python scripts\compare_benchmark.py reports\benchmark\phi3_cot_v3 reports\benchmark\phi3_cot_v4
python scripts\final_eval.py --config configs\training_phi3_v4.yaml --out runs\closed_loop `
    --scenario unsignalized_intersection --model expert --model v4=models\phi3_cot_v4_round_00\adapter
python scripts\run_scenario.py lane_merge --episodes 3            # episodi con le policy esperte
python scripts\run_learned.py lane_merge --gui                    # il modello guida gli agenti in sumo-gui
python scripts\run_learned.py lane_merge --carla                  # ... e in CARLA (CarlaUE4.exe avviato)
python -m pytest                                     # test (-m "not sumo" per i soli unitari)
```

Output principali:
- `data/raw/<scenario>/<episodio>/traces.jsonl`: una decisione (`DecisionStep`) per riga;
- `data/processed/{instruct,cot}/{train,val,test}.jsonl`: campioni in formato chat; `meta.moment` è il momento
  raro della decisione (`src/dataset/moments.py`, dataset 1.8.0, `reports/quality/dataset_1_8`);
- `data/qa2/`, `data/qa3/`: domande di addestramento (qa3 = qa2 invariato + P8-P11, vedi `reports/quality/qa3`);
- `data/benchmarks/`: benchmark di dominio e campioni di manovra congelati;
- `models/<modello>/adapter`: adapter LoRA;
- `reports/`: report di qualità, di addestramento e del benchmark.
