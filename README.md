# Sintesi di dataset agentici per sciami veicolari autonomi

Pipeline per generare tracce decisionali sintetiche (percezione → ragionamento → azione) di veicoli autonomi
connessi che si coordinano via V2V in scenari simulati con SUMO, trasformarle in un dataset di fine-tuning
(instruction-following e Chain-of-Thought) validato e versionato, e addestrare su di esso un modello linguistico
piccolo che poi guida gli agenti nel simulatore e si migliora in closed loop.

## Struttura

```
src/agents/            modello dati (schema.py), agente astratto con memoria (base.py), ragionamento strutturato
src/agents/policies/   policy esperte: merge, intersection, convoy
src/simulation/        TraCI (sumo_env), sensori, canale V2V, runner degli episodi, metriche, co-simulazione CARLA
src/simulation/scenarios/  i tre scenari di sciame + registro
src/dataset/           Fase 2: piano di generazione, curation, formati, metriche di qualità, report
src/training/          Fase 3: fine-tuning LoRA, inferenza veloce, controller, rollout, valutazione, ciclo di auto-miglioramento
configs/scenarios/     parametri e probabilità degli edge case (YAML)
configs/dataset.yaml   piano di generazione e curation (parametri DVC)
configs/quality.yaml   soglie dei quality gate
configs/training.yaml  modello, LoRA, inferenza, benchmark e ciclo di auto-miglioramento
configs/training_lane_merge*.yaml  cicli sulla sola fusione di corsie (_cf: rietichettatura controfattuale; _v3: dataset 1.6.0)
scripts/               run_scenario.py, generate/build/validate_dataset.py, train_sft.py, self_improve.py,
                       counterfactual.py, final_eval.py, run_learned.py
dvc.yaml               pipeline generate -> build -> validate -> train -> self_improve
docs/phase1/           modello agentivo, scenari, diagrammi UML
docs/phase2/           sintesi del dataset, metriche di qualità
docs/phase3/           fine-tuning, auto-miglioramento, demo
docs/schema/           JSON Schema dei record del dataset
reports/quality/       report di qualità del dataset (report.md, metrics.json, figure)
reports/training/      report del fine-tuning e dei round di auto-miglioramento
tests/                 test unitari e di integrazione con SUMO
```

## Requisiti

Python 3.12 (`.venv`), SUMO ≥ 1.20 con `SUMO_HOME` impostata, dipendenze in `requirements.txt`. Per la Fase 3 una
GPU CUDA (sviluppato su una RTX 3070 da 8 GB); per la demo 3D CARLA 0.9.15 (`configs/paths.yaml`) e un secondo
ambiente Python 3.10 con il client della stessa versione:

```powershell
py -3.10 -m venv .venv-carla
.venv-carla\Scripts\pip install carla==0.9.15 lxml
```

## Uso rapido

```powershell
.venv\Scripts\activate
dvc repro validate                           # genera, cura e valida l'intero dataset
dvc repro train                              # round 0: fine-tuning LoRA sul dataset
dvc repro                                    # + ciclo di auto-miglioramento (benchmark, round, report)
dvc metrics show                             # metriche di qualità e del modello
python scripts\run_scenario.py lane_merge --episodes 3            # episodi singoli con le policy esperte
python scripts\run_learned.py lane_merge --gui                    # il modello guida gli agenti in sumo-gui
python scripts\run_learned.py lane_merge --carla                  # ... e in CARLA (CarlaUE4.exe avviato)
python scripts\final_eval.py --config configs\training_lane_merge_v3.yaml --out runs\final_lane_merge `
    --model expert --model round_00=models\round_00\adapter        # valutazione finale su 100 episodi con semi nuovi
python -m pytest                             # test (-m "not sumo" per i soli unitari)
```

Output:

- `data/raw/<scenario>/<episodio>/`: `traces.jsonl` (un `DecisionStep` per riga), `metadata.json`,
  `generation.json`; `data/raw/manifest.json` riassume la generazione;
- `data/processed/{instruct,cot}/{train,val,test}.jsonl`: campioni in formato chat (`messages`) + `meta`;
- `data/splits/episodes.json`: assegnazione degli episodi agli split;
- `models/round_00/adapter`: adapter LoRA del round 0;
- `runs/self_improve/`: rollout, dati selezionati, adapter e benchmark di ogni round (`rounds.json`);
- `reports/quality/report.md`, `reports/training/report.md`: report.

Dettagli: [modello agentivo](docs/phase1/modello_agentivo.md), [scenari](docs/phase1/scenari.md),
[sintesi del dataset](docs/phase2/sintesi_dataset.md), [qualità](docs/phase2/qualita.md),
[fine-tuning e auto-miglioramento](docs/phase3/fine_tuning.md).
