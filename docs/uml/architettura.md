# Architettura del codice: diagrammi UML

Tre viste dello stesso codice, ricavate dagli `import` effettivi dei moduli (`src/`, `scripts/`) e da `dvc.yaml`:

1. **Pipeline**: stage DVC, script, configurazioni e artefatti che si passano;
2. **Dipendenze tra i moduli**: package, poi i moduli strato per strato (chi importa chi);
3. **Gerarchie e interfacce** (diagramma delle classi): le classi astratte e i protocolli che rendono intercambiabili policy, scenari e controller.

I diagrammi sono in [Mermaid](https://mermaid.js.org/) (GitHub li disegna direttamente); le versioni SVG sono accanto a questo file.

## 1. Pipeline: stage DVC, script e configurazioni

```mermaid
flowchart LR
    subgraph CFG["configs/"]
        scen_yaml["scenarios/*.yaml"]
        dataset_yaml["dataset.yaml"]
        quality_yaml["quality.yaml"]
        training_yaml["training.yaml<br/>training_lane_merge*.yaml"]
    end

    subgraph DVC["stage DVC (dvc.yaml) → scripts/"]
        generate["generate<br/>generate_dataset.py"]
        build["build<br/>build_dataset.py"]
        validate["validate<br/>validate_dataset.py"]
        train["train<br/>train_sft.py"]
        self_improve["self_improve<br/>self_improve.py"]
    end

    subgraph ART["artefatti"]
        raw[("data/raw<br/>tracce degli episodi")]
        processed[("data/processed, data/splits<br/>campioni instruct / cot")]
        quality_rep[("reports/quality")]
        round0[("models/round_00<br/>adapter LoRA")]
        runs[("runs/self_improve*<br/>round, benchmark, adapter")]
        training_rep[("reports/training")]
    end

    demo["run_learned.py<br/>demo in sumo-gui / CARLA"]
    run_scenario["run_scenario.py<br/>episodio con le policy esperte"]
    final_eval["final_eval.py<br/>valutazione finale su semi nuovi"]
    counterfactual["counterfactual.py<br/>rami controfattuali dei rollout"]

    scen_yaml --> generate
    dataset_yaml --> generate & build
    quality_yaml --> validate
    training_yaml --> train & self_improve & demo & final_eval & counterfactual

    generate --> raw --> build --> processed
    raw & processed --> validate --> quality_rep
    processed --> train --> round0
    round0 & processed --> self_improve --> runs & training_rep
    runs --> demo & final_eval & counterfactual
    scen_yaml --> run_scenario
```

## 2. Dipendenze tra i moduli

Una freccia tratteggiata `A ..> B` significa "A importa B"; una freccia con triangolo indica una classe del modulo che eredita da una classe dell'altro. Per leggibilità le dipendenze sono divise in tre viste e sono omesse le frecce verso i due moduli usati quasi ovunque:

- `src/agents/schema.py`, il modello dei dati (percezione, messaggi V2V, ragionamento, `DecisionStep`), importato da 26 moduli;
- `src/utils/config.py`, percorsi del progetto e setup di SUMO/CARLA, importato da tutti gli script.

### 2.1 Package

```mermaid
flowchart TB
    scripts["scripts/<br/>entry point degli stage DVC e delle demo"]
    training["src/training<br/>fine-tuning, inferenza, closed loop"]
    dataset["src/dataset<br/>generazione, curation, formati, qualità"]
    simulation["src/simulation<br/>SUMO, scenari, runner, CARLA"]
    agents["src/agents<br/>schema, agente PRA, policy esperte"]
    utils["src/utils<br/>config"]

    scripts -.-> training & dataset & simulation
    training -.-> dataset & simulation & agents
    dataset -.-> simulation & agents
    simulation -.-> agents
    scripts & training & simulation -.-> utils
```

Le dipendenze vanno in una sola direzione (nessun ciclo di import): gli agenti non conoscono il simulatore, il simulatore non conosce il dataset, e solo `training` vede tutti gli strati.

### 2.2 Agenti e simulazione

```mermaid
classDiagram
    direction LR

    namespace agents {
        class agent_base {
            VehicleAgent
            AgentMemory
        }
        class reasoning {
            ReasoningBuilder
            assess_risk()
        }
        class policies_common {
            safe_gap()
            car_following_options()
        }
        class policies_merge {
            MergeAgent
        }
        class policies_intersection {
            IntersectionAgent
        }
        class policies_convoy {
            ConvoyAgent
        }
    }

    namespace simulation {
        class sumo_env {
            SumoEnv
            CoSimulation
        }
        class ports {
            free_port()
            worker_slot_initializer()
        }
        class sensors {
            SensorModel
        }
        class v2v {
            V2VChannel
        }
        class sim_metrics {
            EpisodeStats
        }
        class netgen {
            build_network()
        }
        class runner {
            Episode
            EpisodeRunner
            DecisionController
        }
        class scenario_registry {
            create_scenario()
            load_config()
        }
        class scenario_base {
            Scenario
            ScenarioConfig
        }
        class scenario_lane_merge {
            LaneMergeScenario
        }
        class scenario_intersection {
            UnsignalizedIntersectionScenario
        }
        class scenario_convoy {
            AdaptiveConvoyScenario
        }
        class cosim {
            CarlaCoSimulation
        }
        class carla_bridge {
            main()
        }
    }

    agent_base <|-- policies_merge
    agent_base <|-- policies_intersection
    agent_base <|-- policies_convoy
    policies_merge ..> policies_common
    policies_intersection ..> policies_common
    policies_convoy ..> policies_common
    policies_common ..> reasoning

    runner ..> agent_base
    runner ..> scenario_base
    runner ..> sensors
    runner ..> v2v
    runner ..> sim_metrics
    runner ..> sumo_env
    sensors ..> sumo_env
    sumo_env ..> ports
    netgen ..> sumo_env
    scenario_base ..> agent_base
    scenario_base ..> sumo_env
    scenario_base ..> v2v
    scenario_base <|-- scenario_lane_merge
    scenario_base <|-- scenario_intersection
    scenario_base <|-- scenario_convoy
    scenario_lane_merge ..> policies_merge
    scenario_intersection ..> policies_intersection
    scenario_convoy ..> policies_convoy
    scenario_lane_merge ..> netgen
    scenario_intersection ..> netgen
    scenario_convoy ..> netgen
    scenario_registry ..> scenario_lane_merge
    scenario_registry ..> scenario_intersection
    scenario_registry ..> scenario_convoy
    cosim ..> sumo_env
    cosim ..> carla_bridge : avvia come processo
```

Ogni scenario (`simulation/scenarios/*.py`) costruisce la rete con `netgen` e crea gli agenti con la policy esperta corrispondente; `runner` fa avanzare SUMO, passa a ogni agente la percezione (`sensors`) e i messaggi (`v2v`) e raccoglie le metriche. `Episode` esegue l'episodio un passo alla volta, con `checkpoint()` e `fork()` per i rami controfattuali. `ports` dà a ogni processo che avvia SUMO in parallelo un insieme di porte TraCI disgiunto da quello degli altri.

### 2.3 Dataset e training

I moduli nel gruppo `uso` sono quelli della vista 2.2 usati da questi package.

```mermaid
classDiagram
    direction LR

    namespace uso {
        class runner
        class scenario_registry
        class sumo_env
        class ports
        class agent_base
        class policies_common
        class reasoning
    }

    namespace dataset {
        class generation {
            EpisodeSpec
            run_episode()
        }
        class io {
            load_episode()
        }
        class curation {
            reduce_redundancy()
            balance()
        }
        class formats {
            render_prompt()
            to_sample()
            parse_answer()
        }
        class dataset_build {
            build()
        }
        class quality {
            evaluate()
        }
        class dataset_report {
            make_figures()
        }
    }

    namespace training {
        class training_config {
            TrainingConfig
            GateSettings
        }
        class data {
            conversation()
        }
        class sft {
            train()
        }
        class inference {
            DecisionModel
            GraphDecoder
        }
        class controller {
            LearnedController
        }
        class rollout {
            ModelController
            run_rollouts()
            curriculum()
        }
        class evaluation {
            closed_loop_metrics()
            paired_difference()
        }
        class counterfactual {
            run()
        }
        class loop {
            run()
            gate()
            benchmark()
        }
        class final_eval {
            evaluate()
        }
        class training_report {
            write_report()
        }
    }

    generation ..> runner
    generation ..> scenario_registry
    generation ..> ports
    io ..> generation
    dataset_build ..> curation
    dataset_build ..> formats
    dataset_build ..> io
    quality ..> curation
    quality ..> formats
    quality ..> io
    quality ..> reasoning
    formats ..> policies_common : safe_gap()

    training_config ..> formats
    training_config ..> generation
    data ..> formats
    sft ..> training_config
    sft ..> data
    inference ..> training_config
    controller ..> agent_base
    controller ..> formats
    controller ..> data
    rollout ..> runner
    rollout ..> scenario_registry
    rollout ..> generation
    rollout ..> training_config
    rollout ..> controller
    rollout ..> inference
    rollout ..> ports
    evaluation ..> controller
    evaluation ..> formats
    evaluation ..> io
    loop ..> training_config
    loop ..> data
    loop ..> sft
    loop ..> inference
    loop ..> rollout
    loop ..> evaluation
    loop ..> counterfactual
    loop ..> formats
    counterfactual ..> runner : Episode.fork()
    counterfactual ..> scenario_registry
    counterfactual ..> sumo_env
    counterfactual ..> ports
    counterfactual ..> agent_base
    counterfactual ..> policies_common
    counterfactual ..> formats
    counterfactual ..> training_config
    counterfactual ..> controller
    counterfactual ..> evaluation
    counterfactual ..> rollout
    final_eval ..> training_config
    final_eval ..> evaluation
    final_eval ..> loop
    training_report ..> loop
    training_report ..> dataset_report
```

`formats` è il punto d'incontro fra le fasi: lo stesso testo del prompt serve a costruire il dataset (fase 2), ad addestrare il modello e a interrogarlo in closed loop (fase 3), e per calcolare la distanza di sicurezza mostrata nel prompt usa la stessa `safe_gap()` delle policy esperte.

### 2.4 Script

| Script | Stage DVC | Moduli usati |
| --- | --- | --- |
| `generate_dataset.py` | `generate` | `dataset/generation` |
| `build_dataset.py` | `build` | `dataset/build` |
| `validate_dataset.py` | `validate` | `dataset/formats`, `io`, `quality`, `report`; `simulation/scenarios` |
| `train_sft.py` | `train` | `training/config`, `data`, `sft` |
| `self_improve.py` | `self_improve` | `training/config`, `loop`, `report` |
| `counterfactual.py` | — | `training/config`, `counterfactual` |
| `final_eval.py` | — | `training/config`, `final_eval` |
| `run_scenario.py` | — | `simulation/runner`, `scenarios` |
| `run_learned.py` | — | `simulation/runner`, `scenarios`, `cosim`; `training/config`, `controller`, `inference`, `evaluation`, `loop`, `sft` |
| `export_schema.py` | — | `agents/schema` |

## 3. Gerarchie e interfacce

```mermaid
classDiagram
    direction TB

    class VehicleAgent {
        <<abstract>>
        +descriptor: AgentDescriptor
        +memory: AgentMemory
        +step(perception) Reasoning, Action
        +reason(perception)* Reasoning
        +act(perception, reasoning) Action
    }
    class MergeAgent
    class IntersectionAgent
    class ConvoyAgent
    VehicleAgent <|-- MergeAgent
    VehicleAgent <|-- IntersectionAgent
    VehicleAgent <|-- ConvoyAgent

    class Scenario {
        <<abstract>>
        +config: ScenarioConfig
        +build(workdir)* Path
        +create_agent(vid, env)* VehicleAgent
        +road_context(env, vid)* RoadContext
        +finished(ctx) bool
    }
    class LaneMergeScenario {
        +finished(ctx) bool
    }
    class UnsignalizedIntersectionScenario
    class AdaptiveConvoyScenario
    Scenario <|-- LaneMergeScenario
    Scenario <|-- UnsignalizedIntersectionScenario
    Scenario <|-- AdaptiveConvoyScenario
    Scenario ..> VehicleAgent : crea gli agenti

    class Episode {
        +advance() bool
        +checkpoint(path) Checkpoint
        +fork(checkpoint, label) Episode
    }
    class EpisodeRunner {
        +until_finished: bool
        +run() EpisodeResult
    }
    EpisodeRunner ..> Episode : esegue
    class DecisionController {
        <<protocol>>
        +start(episode_id)
        +decide(batch) list~Action~
        +finish(episode_dir)
    }
    class LearnedController {
        +complete
        +shield: bool
    }
    class ModelController {
        +__call__() DecisionController
    }
    class DecisionModel {
        +complete(conversations) list~str~
    }
    class CoSimulation {
        <<protocol>>
        +sumo_port: int
        +attach(sumocfg)
        +detach()
    }
    class CarlaCoSimulation

    EpisodeRunner o-- Scenario
    EpisodeRunner o-- "0..1" DecisionController
    EpisodeRunner o-- "0..1" CoSimulation
    DecisionController <|.. LearnedController
    CoSimulation <|.. CarlaCoSimulation
    LearnedController ..> DecisionModel : complete()
    ModelController ..> LearnedController : crea in ogni processo worker
```

- **Policy esperte**: ogni scenario usa la propria sottoclasse di `VehicleAgent`, che implementa `reason()`; il runner vede solo l'interfaccia comune.
- **Controller**: senza controller il runner esegue le azioni degli esperti (generazione del dataset); con un `LearnedController` esegue quelle del modello, mentre le decisioni degli esperti restano come etichette (DAgger, benchmark). `ModelController` è la ricetta serializzabile che ogni processo dei rollout paralleli usa per caricare la propria copia del modello.
- **Fine dell'episodio**: con `until_finished` il runner si ferma appena `Scenario.finished()` è vero (nella fusione di corsie: tutti i veicoli della rampa immessi o falliti), entro la durata massima configurata.
- **Co-simulazione**: `CarlaCoSimulation` è un secondo client TraCI che replica l'episodio in CARLA tramite `carla_bridge.py`, eseguito con l'interprete di `.venv-carla`.

I file SVG si rigenerano da questo documento con [mermaid-cli](https://github.com/mermaid-js/mermaid-cli) (`mmdc -i <blocco>.mmd -o <nome>.svg`).
