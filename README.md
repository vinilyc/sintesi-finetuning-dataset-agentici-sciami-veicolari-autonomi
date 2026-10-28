# Sintesi di dataset agentici per sciami veicolari autonomi

Pipeline per generare tracce decisionali sintetiche (percezione → ragionamento → azione) di veicoli autonomi
connessi che si coordinano via V2V in scenari simulati con SUMO.

## Struttura

```
src/agents/            modello dati (schema.py), agente astratto (base.py), ragionamento strutturato
src/agents/policies/   policy esperte: merge, intersection, convoy
src/simulation/        TraCI (sumo_env), sensori, canale V2V, runner degli episodi, metriche
src/simulation/scenarios/  i tre scenari di sciame + registro
configs/scenarios/     parametri e probabilità degli edge case (YAML)
scripts/               run_scenario.py (genera episodi), export_schema.py (JSON Schema)
docs/phase1/           modello agentivo, scenari, diagrammi UML
docs/schema/           JSON Schema dei record del dataset
tests/                 test unitari e di integrazione con SUMO
```

## Requisiti

Python 3.12 (`.venv`), SUMO ≥ 1.20 con `SUMO_HOME` impostata, dipendenze in `requirements.txt`.

## Uso rapido

```powershell
.venv\Scripts\python scripts\run_scenario.py lane_merge --episodes 3
.venv\Scripts\python scripts\run_scenario.py adaptive_convoy --edge-case cut_in --gui
.venv\Scripts\python -m pytest
```

Ogni episodio produce `data/raw/<scenario>/<scenario>_seedNNNNN/traces.jsonl` (un `DecisionStep` per riga)
e `metadata.json` (configurazione, variante campionata, metriche). Dettagli in
[docs/phase1/modello_agentivo.md](docs/phase1/modello_agentivo.md) e [docs/phase1/scenari.md](docs/phase1/scenari.md).
