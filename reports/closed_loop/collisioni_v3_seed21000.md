# v3 all'incrocio, seed 21000: collisioni e teletrasporto (14/12/2026)

Episodio nominale di selezione, v3 (adapter `phi3_cot_v3_round_00`, dataset 1.7.0 + qa2), batch 6, regola di arresto 5x
(soglia 8147 s, non raggiunta).

## Risultato dell'episodio

| | esperto | v3 |
|---|---|---|
| tempo perso | 1629,4 s | 787,2 s |
| collisioni fra agenti | 0 | 3 |
| veicoli rimossi per collisione | 0 | 6 |
| veicoli teletrasportati | 0 | 1 |
| quasi-incidenti | 1 | 8 |
| interventi dell'esperto | – | 57 su 3434 (1,7 %) |

I 6 veicoli "non arrivati" sono i 6 coinvolti nelle collisioni: SUMO li rimuove (`--collision.action remove`).
Il throughput 42 li conta come arrivati. Da quel momento i veicoli rimossi smettono di accumulare tempo perso, quindi
787 s non è un miglioramento sull'esperto.

## Le tre collisioni hanno la stessa causa

| tempo | veicoli | dinamica |
|---|---|---|
| 25,2 s | ag_S_0 (S→N) contro ag_W_0 (W→E) | entrambi cedono senza rallentare |
| 51,7 s | ag_W_5 (W→E) contro ag_N_1 (N→S) | entrambi cedono senza rallentare |
| 54,7 s | ag_N_2 (N→S) contro ag_W_6 (W→S) | ag_N_2 cede senza rallentare, ag_W_6 rallenta poco |

1. Il modello sceglie la manovra giusta, `yield`, ma con `target_speed` uguale alla velocità attuale (13,9–14,6 m/s).
   Nello stesso stato l'esperto scende passo per passo: 12,3 → 10,6 → 8,0 → 5,5 m/s.
2. A 0–2 m dalla linea il modello passa a `stop`, ma a 10–14 m/s non riesce più a fermarsi.
3. Il veicolo entra nell'area di conflitto, dove la regola "non fermarti dentro l'incrocio" lo fa proseguire.
4. Due veicoli in questa situazione si scontrano.

Lo shield è intervenuto una sola volta (ag_N_2 a 54,0 s), quando era ormai tardi.

## Perché: nel dataset 1.7.0 il calcolo non è scritto

Nel ragionamento dell'esperto, dal dataset 1.8.0 (commit c48586f), c'è il passo
`Yield speed: sqrt(2 x a x (d - 1)) = ... m/s stops me 1 m before the line`.

| dataset (train) | etichette `yield` all'incrocio | con velocità sotto quella attuale | con il calcolo scritto |
|---|---|---|---|
| 1.7.0 (v3) | 3000 | 1465 (49 %) | 0 (0 %) |
| 1.8.0 (v4, v5) | 6270 | 3120 (50 %) | 6270 (100 %) |

Nel dataset 1.7.0 metà dei `yield` chiede di rallentare, ma il numero non è mai motivato: il modello deve indovinarlo
senza vedere la formula. Nemmeno qa2 e qa3 contengono il calcolo.

Quota di decisioni del modello in cui l'esperto rallenta e il modello no (target entro 0,1 m/s dalla velocità attuale):

| episodio | casi | il modello non rallenta | frenate tardive (≥ 8 m/s a < 5 m) |
|---|---|---|---|
| v3, seed 21000 | 335 | 17 % | 9 |
| v3, seed 20000 | 113 | 52 % | 10 |
| v4, seed 20000 | 263 | 7 % | 0 |
| v5, seed 20000 | 270 | 6 % | 4 |

L'errore c'era già sul seed 20000, dove il v3 ha battuto l'esperto: lì il traffico più leggero non ha portato a
collisioni. Il testo 1.8.0 lo riduce di circa 8 volte.

## Il teletrasporto: un errore di geometria

ag_E_6 (E→W) resta fermo alla linea da 98 s a 157,5 s. Dopo 60 s (`time_to_teleport`) SUMO lo teletrasporta.

- **Cosa dice l'esperto.** Da 104 s chiede `proceed`: "Not conflicting: 2 from my own arm E (lane order)". In più
  vale la regola anti-attesa, perché il veicolo aspetta da 6 s.
- **Cosa risponde il modello.** Per 54 s: "ag_E_7 (E->S) goes before me: ... it comes from E, on my right (I come
  from E)", e quindi `stop`. ag_E_7 è il veicolo che lo segue sullo stesso braccio.
- **Effetto.** I due veicoli si bloccano a vicenda: ag_E_6 aspetta ag_E_7, che è dietro di lui e aspetta ag_E_6.

| errore nel ragionamento del modello | v3 21000 | v3 20000 | v4 20000 | v5 20000 |
|---|---|---|---|---|
| veicolo del proprio braccio trattato come conflitto con precedenza | 4,0 % (133 su 134 da ag_E_6 e ag_E_7) | 0 | 0 | 0 |
| precedenza contraddittoria ("I go before X: I arrive first", con ETA più tardi) | 1,7 % | 1,1 % | 1,6 % | 2,3 % |

È il tipo di errore che affronta la riga del conflitto nel prompt (`conflict_feature`, da `path_relation`). Qui compare in un
solo episodio, ma dura abbastanza da provocare il teletrasporto.
