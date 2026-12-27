# Architettura del codice: diagrammi UML

Cinque viste dello stesso codice, ricavate dagli `import` effettivi dei moduli (`src/`, `scripts/`) e da `dvc.yaml`.

Le prime due sono i diagrammi richiesti dalla proposta (componenti e sequenze), in notazione UML standard con
[PlantUML](https://plantuml.com/). I sorgenti sono in [plantuml/](plantuml/) e gli SVG accanto a questo file.

1. **Componenti**: i cinque blocchi del sistema, i dati che si passano e i programmi esterni;
2. **Sequenze**: un passo di simulazione con le regole esperte, la decisione presa dal modello,
   l'addestramento con la valutazione.

Queste due viste restano volutamente ad alto livello, per spiegare il sistema. Le altre tre, in
[Mermaid](https://mermaid.js.org/) (GitHub le disegna direttamente), scendono nella struttura interna del
codice:

3. **Pipeline**: stage DVC, script, configurazioni e artefatti;
4. **Dipendenze tra i moduli**: package, poi i moduli strato per strato (chi importa chi);
5. **Gerarchie e interfacce** (diagramma delle classi): le classi astratte e i protocolli che rendono
   intercambiabili policy, scenari e controller.

Rigenerare gli SVG dei diagrammi PlantUML (Java 17 e il jar di PlantUML, non incluso nel repository):

```powershell
java -jar plantuml.jar -tsvg -charset UTF-8 -o .. docs/uml/plantuml/*.puml
```

## 1. Componenti

![Diagramma dei componenti](componenti.svg)

Cinque blocchi, uno per package di `src/`.

| Componente | Package | Cosa fa |
|---|---|---|
| Agenti | `src/agents` | ogni veicolo percepisce, ragiona e sceglie un'azione con le regole del suo scenario |
| Simulazione | `src/simulation` | fa avanzare SUMO, consegna i messaggi V2V, chiede le decisioni agli agenti e le applica |
| Dataset | `src/dataset` | esegue gli episodi, trasforma le tracce in campioni di addestramento e ne misura la qualità |
| Benchmark | `src/benchmark` | costruisce le domande spaziali e temporali e assegna il punteggio alle risposte |
| Modello | `src/training` | addestra Phi-3-mini con LoRA e lo usa per guidare gli agenti in simulazione |

**Perché il sistema è modulare.** La simulazione chiede le decisioni attraverso un'interfaccia unica
(`DecisionController`). Non sa se a rispondere sono le regole esperte o il modello. Per questo lo stesso codice
serve sia a generare il dataset sia a valutare il modello.

## 2. Sequenze

### 2.1 Un passo di simulazione con le regole esperte

![Sequenza di un passo con le regole esperte](sequenza_passo_esperto.svg)

Ogni 0,5 s di simulazione:
1. ogni agente riceve la sua percezione;
2. ragiona e sceglie una manovra;
3. solo quando tutti hanno deciso, le azioni vengono applicate.

In questo modo nessun agente vede in anticipo la scelta di un altro. Ogni decisione diventa una traccia del
dataset, con la forma percezione → ragionamento → azione.

### 2.2 La decisione presa dal modello

![Sequenza della decisione del modello](sequenza_decisione_modello.svg)

Il controller mostra al modello la scena di ogni agente e legge la decisione dalla risposta. Se la risposta non
si legge, o porterebbe a una situazione pericolosa, si esegue l'azione della regola esperta, e il caso viene
contato nei risultati. Il modello quindi non può causare incidenti per un errore di formato. Questa parte
copre l'obiettivo O6 (un agente che usa il modello per decidere in simulazione).

### 2.3 Addestramento e valutazione

![Sequenza di addestramento e valutazione](sequenza_addestramento_valutazione.svg)

**Addestramento.** Phi-3-mini resta congelato; si aggiornano solo i pesi LoRA (circa lo 0,7% dei parametri).
Avviene sul server GPU e riparte dall'ultimo checkpoint se si interrompe.

**Valutazione.** Il modello risponde alle domande del benchmark. Il report riporta:
- l'accuratezza per tipo di domanda;
- il confronto con il modello precedente (test di McNemar sulle stesse domande).

Questa parte copre l'obiettivo O5.

## 3. Pipeline: stage DVC, script e configurazioni

```mermaid
flowchart LR
    subgraph CFG["configs/"]
        scen_yaml["scenarios/*.yaml"]
        dataset_yaml["dataset.yaml"]
        quality_yaml["quality.yaml"]
        bench_yaml["benchmark.yaml"]
        phi3_yaml["training_phi3*.yaml"]
        training_yaml["training*.yaml<br/>(Qwen, estensione)"]
    end

    subgraph DVC["stage DVC (dvc.yaml) → scripts/"]
        generate["generate<br/>generate_dataset.py"]
        build["build<br/>build_dataset.py"]
        validate["validate<br/>validate_dataset.py"]
        qa["qa, qa2, qa3<br/>build_qa.py"]
        benchmark["benchmark<br/>build_benchmark.py"]
        train_phi3["train_phi3_r0, _v2, _v3, _v4<br/>train_sft.py"]
        train["train (congelato)<br/>train_sft.py"]
        self_improve["self_improve (congelato)<br/>self_improve.py"]
    end

    subgraph ART["artefatti"]
        raw[("data/raw<br/>tracce degli episodi")]
        processed[("data/processed, data/splits<br/>campioni instruct / cot")]
        quality_rep[("reports/quality")]
        qa_data[("data/qa, data/qa2, data/qa3<br/>domande di addestramento")]
        bench_data[("data/benchmarks<br/>benchmark di dominio")]
        phi3[("models/phi3_cot_*<br/>adapter LoRA")]
        bench_rep[("reports/benchmark")]
        round0[("models/round_00")]
        runs[("runs/self_improve*")]
    end

    eval["eval_benchmark.py<br/>compare_benchmark.py"]
    demo["run_learned.py, serve_model.py<br/>demo in sumo-gui / CARLA"]
    final_eval["final_eval.py<br/>closed loop su semi nuovi"]
    run_scenario["run_scenario.py<br/>episodio con le policy esperte"]

    scen_yaml --> generate & run_scenario
    dataset_yaml --> generate & build & qa
    quality_yaml --> validate
    bench_yaml --> benchmark & eval
    phi3_yaml --> train_phi3 & eval & demo & final_eval
    training_yaml --> train & self_improve

    generate --> raw --> build --> processed
    raw & processed --> validate --> quality_rep
    raw --> qa --> qa_data
    raw --> benchmark --> bench_data
    processed & qa_data --> train_phi3 --> phi3
    phi3 & bench_data --> eval --> bench_rep
    phi3 --> demo & final_eval
    processed --> train --> round0 --> self_improve --> runs
```

Il fine-tuning di Phi-3 gira sul server GPU. L'adapter si riporta sul PC e si registra con
`dvc commit train_phi3_v4` (dopo `dvc unfreeze train_phi3_v4`), senza rieseguire lo stage.

Il round 0, il v2 e il v3 di Phi-3 e gli stage del Qwen sono **congelati** (`frozen`): sono stati addestrati su versioni
precedenti del dataset, e `dvc repro` non li riesegue. I loro output restano versionati.

## 4. Dipendenze tra i moduli

Una freccia tratteggiata `A ..> B` significa "A importa B"; una freccia con triangolo indica una classe del
modulo che eredita da una classe dell'altro. Per leggibilità le dipendenze sono divise in viste e sono omesse
le frecce verso i due moduli usati quasi ovunque:

- `src/agents/schema.py`, il modello dei dati (percezione, messaggi V2V, ragionamento, `DecisionStep`);
- `src/utils/config.py`, percorsi del progetto e setup di SUMO/CARLA, importato da tutti gli script.

### 4.1 Package

```mermaid
flowchart TB
    scripts["scripts/<br/>entry point degli stage DVC e delle demo"]
    training["src/training<br/>fine-tuning, inferenza, closed loop, servizio HTTP"]
    benchmark["src/benchmark<br/>domande spaziali e temporali, punteggio"]
    dataset["src/dataset<br/>generazione, curation, formati, domande, qualità"]
    simulation["src/simulation<br/>SUMO, scenari, runner, CARLA"]
    agents["src/agents<br/>schema, agente PRA, policy esperte"]
    utils["src/utils<br/>config"]

    scripts -.-> training & benchmark & dataset & simulation
    training -.-> dataset & simulation & agents
    benchmark -.-> dataset & agents
    dataset -.-> benchmark & simulation & agents
    simulation -.-> agents
    scripts & training & simulation -.-> utils
```

A livello di moduli non ci sono cicli di import. Gli agenti non conoscono il simulatore, il simulatore non
conosce il dataset, e solo `training` vede tutti gli strati.

Fra i package `dataset` e `benchmark` le dipendenze vanno nelle due direzioni, ma su moduli diversi:
- `dataset/qa.py` → `benchmark/questions.py`;
- `benchmark/questions.py` → `dataset/formats.py`, `dataset/io.py`.


### 4.2 Agenti e simulazione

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

### 4.3 Dataset, benchmark e training

I moduli nel gruppo `uso` sono quelli della vista 4.2 usati da questi package.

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
        class policies_merge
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
        class qa {
            build()
            PRIMITIVES
        }
        class moments {
            moment_of()
            MOMENTS
        }
    }

    namespace benchmark {
        class questions {
            GENERATORS
            build()
        }
        class scoring {
            score()
            summarize()
            compare()
        }
    }

    namespace training {
        class training_config {
            TrainingConfig
            GateSettings
        }
        class data {
            conversation()
            stratified_subsample()
        }
        class sft {
            train()
        }
        class models {
            load_causal_lm()
        }
        class inference {
            DecisionModel
            GraphDecoder
        }
        class service {
            ModelServer
            RemoteModel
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
    dataset_build ..> moments
    quality ..> curation
    quality ..> formats
    quality ..> io
    quality ..> reasoning
    formats ..> policies_common : safe_gap()
    formats ..> policies_intersection : path_relation()
    qa ..> questions : generatori
    qa ..> io
    questions ..> formats : render_prompt()
    questions ..> io
    questions ..> policies_merge

    training_config ..> formats
    training_config ..> generation
    data ..> formats
    data ..> moments
    sft ..> training_config
    sft ..> data
    sft ..> models
    inference ..> training_config
    inference ..> models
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
    final_eval ..> runner : MONOTONE_KPIS
    training_report ..> loop
    training_report ..> dataset_report
```

`formats` è il punto d'incontro fra le fasi: lo stesso testo del prompt serve a costruire il dataset, ad addestrare il modello, a interrogarlo in closed loop e a porre le domande del benchmark, e per calcolare la distanza di sicurezza mostrata nel prompt usa la stessa `safe_gap()` delle policy esperte.

### 4.4 Script

| Script | Stage DVC | Moduli usati |
| --- | --- | --- |
| `generate_dataset.py` | `generate` | `dataset/generation` |
| `build_dataset.py` | `build` | `dataset/build` |
| `validate_dataset.py` | `validate` | `dataset/formats`, `io`, `quality`, `report`; `simulation/scenarios` |
| `build_qa.py` | `qa`, `qa2`, `qa3` | `dataset/qa` |
| `validate_qa.py` | — | `dataset/qa`, `io`; `benchmark/questions` |
| `validate_reasoning.py` | — | `agents/policies/intersection`; `dataset/moments`; `training/config`, `data` |
| `build_benchmark.py` | `benchmark` | `benchmark/questions` |
| `train_sft.py` | `train_phi3_*`, `train` | `training/config`, `data`, `sft` |
| `eval_benchmark.py` | — | `benchmark/scoring`; `training/config`, `data`, `evaluation`, `inference` |
| `compare_benchmark.py` | — | `benchmark/scoring`; `training/data` |
| `build_t3_probe.py` | — | `training/data` |
| `build_regression_set.py` | — | `agents/policies/intersection`, `schema`; `training/data` |
| `eval_regression.py` | — | `dataset/formats`; `training/config`, `data`, `inference` |
| `add_conflict_feature.py` | — | `training/data` |
| `apply_v2v_cap.py` | — | `dataset/formats`; `training/data` |
| `add_leader_line.py` | — | `training/data` |
| `compare_paired.py` | — | `dataset/formats`; `training/data`; `scripts/eval_regression` |
| `expert_share.py` | — | `training/controller` |
| `serve_model.py` | — | `training/config`, `inference`, `service` |
| `self_improve.py` | `self_improve` | `training/config`, `loop`, `report` |
| `counterfactual.py` | — | `training/config`, `counterfactual` |
| `final_eval.py` | — | `training/config`, `final_eval` |
| `run_scenario.py` | — | `simulation/runner`, `scenarios` |
| `run_learned.py` | — | `simulation/runner`, `scenarios`, `cosim`; `training/config`, `controller`, `inference`, `service`, `evaluation`, `loop`, `sft` |
| `export_schema.py` | — | `agents/schema` |

## 5. Gerarchie e interfacce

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
        +retract(action)
        +adopt(action)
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
- **Controller**: senza controller il runner esegue le azioni degli esperti (generazione del dataset); con un `LearnedController` esegue quelle del modello, mentre le decisioni degli esperti restano come etichette (DAgger, benchmark). Prima di eseguire la risposta del modello, `execute()` ritira i messaggi dell'esperto (`retract`) e ne riallinea lo stato che dipende dalla decisione all'azione eseguita (`adopt`, ridefinito da ogni policy). `ModelController` è la ricetta serializzabile che ogni processo dei rollout paralleli usa per caricare la propria copia del modello.
- **Fine dell'episodio**: con `until_finished` il runner si ferma appena `Scenario.finished()` è vero (nella fusione di corsie: tutti i veicoli della rampa immessi o falliti), entro la durata massima configurata.
- **Co-simulazione**: `CarlaCoSimulation` è un secondo client TraCI che replica l'episodio in CARLA tramite `carla_bridge.py`, eseguito con l'interprete di `.venv-carla`.

Per inserire i diagrammi Mermaid in un documento si esportano in SVG con [mermaid-cli](https://github.com/mermaid-js/mermaid-cli) (`mmdc -i <blocco>.mmd -o <nome>.svg`) o da [mermaid.live](https://mermaid.live).
