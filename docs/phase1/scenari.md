# Fase 1 — Scenari di sciame

Tre scenari parametrici e randomizzabili, ciascuno definito da una classe `Scenario`
(`src/simulation/scenarios/`) e da una configurazione YAML (`configs/scenarios/`). Ogni episodio è identificato
dal seed: i parametri espressi come intervallo `[min, max]` vengono campionati uniformemente, e ogni edge case
si attiva con la probabilità indicata (o viene forzato da riga di comando con `--edge-case`). I parametri
effettivi dell'episodio sono salvati in `metadata.json → variant`.

Convenzione degli identificativi: `ag_*` = agente connesso (controllato dalla policy, produce record),
`bg_*` = veicolo legacy o scriptato (guidato da SUMO, osservabile solo dai sensori).

---

## 1. Fusione di corsie (`lane_merge`)

```
 main_in (2 corsie) ──────────► accel (3 corsie) ──────► main_out (2 corsie)
                     ramp ──────┘ corsia 0 = accelerazione, termina al nodo "drop"
```

| Aspetto | Descrizione |
| --- | --- |
| Ruoli | `merging` (rampa), `mainline` (autostrada); dopo l'immissione un `merging` diventa `mainline` |
| Punto di decisione | sulla corsia di accelerazione: immettersi, accelerare/rallentare per allinearsi a un gap, chiedere spazio, prepararsi a fermarsi |
| Protocollo (3.0) | beacon `inform/state` con intenzione, posizione e velocità (ogni 1.5 s sulla rampa, 1 s sulla corsia di accelerazione) fino all'immissione; `request/merge_gap` unicast al futuro follower → `accept` (con piano `open_gap` o `change_lane_left`) o `reject`; si attende la risposta 1.5 s (i legacy non rispondono), nuovo tentativo dopo 3 s |
| Veicolo in immissione | si porta alla velocità della corsia di destinazione e si allinea a un gap (arretra dietro il leader o si porta davanti al follower); se il gap è troppo piccolo e il follower non collabora, lo lascia passare; frena per fermarsi a fine corsia solo quando non c'è più spazio per farlo con 4.5 m/s² |
| Regola a cerniera | passa per primo chi è davanti: un veicolo mainline rifiuta (`reject`, motivo `alongside`) la richiesta di chi è affiancato o dietro, che si immetterà alle sue spalle; un impegno a cedere decade se il veicolo in immissione è rimasto indietro |
| Cooperazione proattiva (mainline cooperativi sulla corsia di destra) | cambio di corsia a sinistra se libera (cortesia); il veicolo in immissione proiettato sulla propria corsia è seguito come *leader virtuale*, così il gap si apre gradualmente prima che serva; arresto dietro un veicolo fermo a fine corsia per farlo entrare |
| Veicolo fermo troppo vicino (3.0) | un mainline a meno di 4 m da un veicolo fermo in immissione, o affiancato a lui, non può più farlo entrare perché SUMO rifiuta il cambio di corsia. Allora non si ferma e lascia l'ingresso al veicolo che lo segue, anche se aveva promesso di cedere. Con il protocollo 2.0 restava ad aspettare e i due veicoli si bloccavano a vicenda, fermando la corsia |
| Accettazione del gap | gap di immissione = gap minimo + 0.6·headway·v (ridotto fino al 40% verso la fine della corsia) + margine cinematico di frenata, scalato per stile (prudente ×1.2, assertivo ×0.75); nel prompt del modello è riportato accanto ai vicini della corsia di destinazione (`safe to merge`) |
| Metriche | tasso di immissioni riuscite, fermate forzate sulla corsia di accelerazione, punto medio di immissione; fluidità: velocità media (tutti i veicoli e solo mainline), tempo complessivo da fermi (veicoli·s sotto 1 m/s), tempo perso rispetto al limite di velocità per episodio |

| Edge case | Effetto |
| --- | --- |
| `dense_traffic` | flusso principale ×1.6 |
| `non_cooperative` | 40% degli agenti mainline rifiuta le richieste |
| `comm_loss` | perdita pacchetti 40% |
| `slow_vehicle` | camion lento sulla corsia destra |
| `short_accel_lane` | corsia di accelerazione di 70 m |

## 2. Incrocio senza semaforo (`unsignalized_intersection`)

Quattro rami a corsia singola (N, E, S, O) su un nodo `right_before_left`. Gli agenti ignorano le precedenze
interne di SUMO (`speedMode 23`) e coordinano l'ordine di attraversamento da soli; i veicoli legacy seguono la
regola della precedenza a destra.

| Aspetto | Descrizione |
| --- | --- |
| Ruolo | `crossing` (con flag `emergency` per il mezzo di soccorso) |
| Zona di coordinamento | 80 m prima della linea di arresto |
| Protocollo | claim broadcast `request/crossing` a ogni decisione (movimento, ETA, impegno, emergenza, tempo di attesa); `inform/crossing status=cleared` all'uscita; TTL 1.5 s |
| Priorità (calcolata localmente, antisimmetrica) | impegnato > emergenza > in attesa da più di 5 s (anti-starvation) > ETA minore (margine 1 s) > precedenza a destra > id |
| Coerenza delle decisioni | ogni claim ricevuto è confrontato con il proprio claim inviato nello stesso istante, così i due veicoli valutano gli stessi dati e la regola antisimmetrica dà la precedenza a uno solo; tra due veicoli impegnati vince chi si è impegnato prima (`committed_at`); entro la distanza di arresto non ci si impegna se manca il claim aggiornato di un veicolo in conflitto (perdita V2V) |
| Veicoli non connessi | rilevati dai sensori: si cede se sono nell'incrocio o arrivano da destra/di fronte; dopo 5 s di attesa si cede solo a chi non può più fermarsi |
| Sicurezza | impegno irrevocabile entro la distanza di arresto; un veicolo è "in coda" solo dietro un leader sulla propria corsia di avvicinamento (un veicolo che attraversa davanti è un conflitto, non una coda); risoluzione dei deadlock come ultima risorsa (8 s, id minore) |
| Metriche | throughput, ritardo medio (agenti e totale), ritardo del mezzo di emergenza, near-miss nell'area di incrocio |

| Edge case | Effetto |
| --- | --- |
| `simultaneous_arrival` | quattro agenti, uno per ramo, arrivano contemporaneamente |
| `emergency_vehicle` | mezzo di soccorso con priorità |
| `legacy_vehicles` | solo il 40% dei veicoli è connesso |
| `comm_loss` | perdita pacchetti 35% |
| `occlusion` | raggio di sensing 30 m e 25% di rilevamenti mancati |
| `heavy_traffic` | flusso ×1.5 |

## 3. Convoglio adattivo (`adaptive_convoy`)

Autostrada a due corsie, tre segmenti (1200 / 800 / 1700 m); il plotone (3–6 veicoli) viaggia sulla corsia
destra seguendo un profilo di velocità di missione con 2 cambi casuali.

| Aspetto | Descrizione |
| --- | --- |
| Ruoli | `platoon_leader`, `platoon_follower`, `free_agent` (veicolo che chiede di unirsi) |
| Leader | velocità di riferimento = min(profilo, limite − 1 m/s), frena in anticipo per veicoli lenti e invia `warn/hazard`; gestisce `request/platoon_join`; trasmette `inform/platoon` con la lista dei membri |
| Follower | CACC: $a = k_g (g - g^*) + k_v (v_{pred} - v) + a_{pred}$, con $g^* = s_0 + h v$, $h = 0.6$ s; con dati V2V del predecessore non aggiornati (> 1 s) passa ad ACC solo sensori con $h = 1.2$ s; in caso di cut-in apre il gap ($h = 1.5$ s) e lo segnala |
| Join | richiesta al leader → accettazione con indicazione della coda → allineamento sulla corsia sinistra → cambio corsia → ruolo `platoon_follower` |
| Metriche | RMS dell'errore di gap, gap minimo, amplificazione della decelerazione coda/leader (string stability), cut-in avvenuto, istante di join |

| Edge case | Effetto |
| --- | --- |
| `leader_hard_brake` | un veicolo davanti al leader frena a 8 m/s per 6 s |
| `cut_in` | inserimento aggressivo tra il 1° e il 2° follower per 15 s |
| `comm_degradation` | finestra di 20 s con perdita pacchetti al 60% |
| `join_request` | un veicolo connesso chiede di unirsi in coda |
| `speed_limit_drop` | segmento centrale limitato a 80 km/h |

---

## Validazione sperimentale (10 seed per scenario, edge case casuali)

| Scenario | Decisioni/episodio | Collisioni | Teleport | Note |
| --- | --- | --- | --- | --- |
| `lane_merge` | 1.4k–3.2k | 0 | 0 | 100% immissioni riuscite |
| `unsignalized_intersection` | 0.5k–6.6k | 0 | 0 | ritardo medio 3–27 s (massimo con traffico intenso) |
| `adaptive_convoy` | 0.7k–1.4k | 0 | 0 | cut-in, frenate e join gestiti |

## Utilizzo

```powershell
# un episodio per scenario (output in data/raw/<scenario>/<episodio>/)
.venv\Scripts\python scripts\run_scenario.py lane_merge --episodes 5 --seed 0
.venv\Scripts\python scripts\run_scenario.py unsignalized_intersection --edge-case emergency_vehicle
.venv\Scripts\python scripts\run_scenario.py adaptive_convoy --edge-case cut_in --gui   # con sumo-gui

# test (unitari + integrazione SUMO)
.venv\Scripts\python -m pytest            # tutti
.venv\Scripts\python -m pytest -m "not sumo"   # solo unitari
```
