# Risultati dei controlli: data\qa3 contro data\backup\qa2_2.0.0

Generato da `scripts/validate_qa.py`: ogni etichetta delle righe nuove ricalcolata dal testo del prompt, con codice indipendente da `src/dataset/qa.py`.

## train

| controllo | esito |
|---|---|
| righe | 9065 -> 11058 (+1993, rimosse 0) |
| righe di qa2 identiche byte per byte | 9065/9065 |
| id univoci | sì |
| episodi fuori dallo split / di test | 0 / 0 |
| scene del benchmark riusate | 0 |
| errori di formato (tutte le righe) | 0 |
| errori nel ricalcolo delle righe nuove | 0 |
| righe identiche / prompt e risposta identici | 0 / 0 |
| righe nuove uguali a meno dei numeri | 2 |
| righe nuove dello stesso veicolo e tipo entro 3 s | 15 |
| coppie di contrasto (stessa scena, domanda diversa) | 313 |
| domande uguali al benchmark / Jaccard massimo con S2-T5 | 0 / 0.4 |

Scorciatoie (accuratezza del miglior predittore che vede un solo indizio, adattato e misurato su train; caso 0,5 per sì/no, 0,33 per i lati; segnalato oltre 0,75):

- P10: d / (v x H) (threshold): 0.831 **ALTO**
- P10: distance (threshold): 0.706
- P10: distance bucket: 0.704
- P10: horizon: 0.5
- P10: kinematic margin reach - d (threshold, the answer by definition): 1.0
- P10: speed bucket: 0.719
- P10: wording: 0.527
- P11: Memory committed: 0.779 **ALTO**
- P11: d / (v x H) (threshold): 0.992 **ALTO**
- P11: distance (threshold): 0.777 **ALTO**
- P11: distance bucket: 0.771 **ALTO**
- P11: horizon: 0.517
- P11: kinematic margin reach - d (threshold): 0.956 **ALTO**
- P11: speed bucket: 0.675
- P11: within the stopping distance d < v^2/9 + 2: 1.0 **ALTO**
- P11: wording: 0.527
- P8: my arm: 0.333
- P8: wording: 0.425
- P9: share of ids naming the arm: 0.65
- P9: my arm: 0.333
- P9: side read from the id (no message): 0.65
- P9: wording: 0.452

Tipi (prima -> dopo): P1 600 -> 600, P10 0 -> 635, P11 0 -> 480, P2 600 -> 758, P3 600 -> 600, P4 600 -> 600, P5 600 -> 600, P6 600 -> 600, P7 600 -> 600, P8 0 -> 240, P9 0 -> 480, S1 1000 -> 1000, S3 1290 -> 1290, T1 1275 -> 1275, T2 1300 -> 1300

Distribuzioni delle righe aggiunte:

- **P10 answer**: no 240, yes 240
- **P10 horizon**: 2 s 120, 3 s 120, 4 s 120, 5 s 120
- **P10 regime**: no-accelerating 60, no-braking 60, no-constant 60, no-stopping 60, yes-accelerating 60, yes-braking 60, yes-constant 60, yes-stopping 60
- **P10 scenario**: lane_merge 27, unsignalized_intersection 453
- **P10 wording**: If your acceleration stays 105, Keeping your current acceleration 128, Kinematically, is the end 118, Purely from your speed 129
- **P10-contrast answer**: no 13, yes 142
- **P10-contrast horizon**: 2 s 63, 3 s 92
- **P10-contrast regime**: no-accelerating 1, no-constant 11, no-stopping 1, yes-accelerating 53, yes-braking 6, yes-constant 80, yes-stopping 3
- **P10-contrast scenario**: unsignalized_intersection 155
- **P10-contrast wording**: If your acceleration stays 35, Keeping your current acceleration 42, Kinematically, is the end 37, Purely from your speed 41
- **P10/P11 contrast: reach vs entry**: reach no / entry no 13, reach yes / entry no 106, reach yes / entry yes 36
- **P11 answer**: no 240, yes 240
- **P11 horizon**: 2 s 234, 3 s 246
- **P11 rule**: no-far-short 48, no-queue 72, no-yield 120, yes-committed 134, yes-free 106
- **P11 wording**: Given your commitment, the 124, Taking into account the 111, Will your car have 121, Within 2 seconds from 54, Within 3 seconds from 70
- **P2-contrast answer**: E 31, N 41, S 39, W 47
- **P2-contrast wording**: According to its V2V 56, From its V2V crossing 52, Which arm is <id> 50
- **P8 answer**: left 80, opposite 80, right 80
- **P8 config**: E-left 20, E-opposite 20, E-right 20, N-left 20, N-opposite 20, N-right 20, S-left 20, S-opposite 20, S-right 20, W-left 20, W-opposite 20, W-right 20
- **P8 wording**: Approaching from E, on 17, Approaching from N, on 10, Approaching from S, on 14, Approaching from W, on 11, Arm E of the 18, Arm N of the 13, Arm S of the 18, Arm W of the 19, Taking E as your 15, Taking N as your 17, Taking S as your 18, Taking W as your 16, You come from arm 54
- **P9 answer**: left 160, opposite 160, right 160
- **P9 config**: E-left 40, E-opposite 40, E-right 40, N-left 40, N-opposite 40, N-right 40, S-left 40, S-opposite 40, S-right 40, W-left 40, W-opposite 40, W-right 40
- **P9 id names the arm**: False 168, True 312
- **P9 wording**: <id> has announced its 110, Combine the arm you 87, Relative to the arm 97, Taking the arm you 89, Which side of your 97

## val

| controllo | esito |
|---|---|
| righe | 905 -> 1088 (+183, rimosse 0) |
| righe di qa2 identiche byte per byte | 905/905 |
| id univoci | sì |
| episodi fuori dallo split / di test | 0 / 0 |
| scene del benchmark riusate | 0 |
| errori di formato (tutte le righe) | 0 |
| errori nel ricalcolo delle righe nuove | 0 |
| righe identiche / prompt e risposta identici | 0 / 0 |
| righe nuove uguali a meno dei numeri | 0 |
| righe nuove dello stesso veicolo e tipo entro 3 s | 2 |
| coppie di contrasto (stessa scena, domanda diversa) | 31 |
| domande uguali al benchmark / Jaccard massimo con S2-T5 | 0 / 0.4 |

Scorciatoie (accuratezza del miglior predittore che vede un solo indizio, adattato su train e misurato su val; caso 0,5 per sì/no, 0,33 per i lati; segnalato oltre 0,75):

- P10: d / (v x H) (threshold): 0.875 **ALTO**
- P10: distance (threshold): 0.75
- P10: distance bucket: 0.75
- P10: horizon: 0.5
- P10: kinematic margin reach - d (threshold, the answer by definition): 1.0
- P10: speed bucket: 0.656
- P10: wording: 0.625
- P11: Memory committed: 0.771 **ALTO**
- P11: d / (v x H) (threshold): 0.979 **ALTO**
- P11: distance (threshold): 0.708
- P11: distance bucket: 0.708
- P11: horizon: 0.479
- P11: kinematic margin reach - d (threshold): 0.917 **ALTO**
- P11: speed bucket: 0.583
- P11: within the stopping distance d < v^2/9 + 2: 1.0 **ALTO**
- P11: wording: 0.438
- P8: my arm: 0.333
- P8: wording: 0.292
- P9: share of ids naming the arm: 0.583
- P9: my arm: 0.333
- P9: side read from the id (no message): 0.583
- P9: wording: 0.271

Tipi (prima -> dopo): P1 60 -> 60, P10 0 -> 47, P11 0 -> 48, P2 60 -> 76, P3 60 -> 60, P4 60 -> 60, P5 60 -> 60, P6 60 -> 60, P7 60 -> 60, P8 0 -> 24, P9 0 -> 48, S1 100 -> 100, S3 128 -> 128, T1 127 -> 127, T2 130 -> 130

Distribuzioni delle righe aggiunte:

- **P10 answer**: no 16, yes 16
- **P10 horizon**: 2 s 8, 3 s 8, 4 s 8, 5 s 8
- **P10 regime**: no-accelerating 4, no-braking 4, no-constant 4, no-stopping 4, yes-accelerating 4, yes-braking 4, yes-constant 4, yes-stopping 4
- **P10 scenario**: lane_merge 1, unsignalized_intersection 31
- **P10 wording**: If your acceleration stays 13, Keeping your current acceleration 4, Kinematically, is the end 9, Purely from your speed 6
- **P10-contrast answer**: no 2, yes 13
- **P10-contrast horizon**: 2 s 7, 3 s 8
- **P10-contrast regime**: no-accelerating 1, no-constant 1, yes-accelerating 5, yes-constant 8
- **P10-contrast scenario**: unsignalized_intersection 15
- **P10-contrast wording**: If your acceleration stays 3, Keeping your current acceleration 6, Kinematically, is the end 4, Purely from your speed 2
- **P10/P11 contrast: reach vs entry**: reach no / entry no 2, reach yes / entry no 10, reach yes / entry yes 3
- **P11 answer**: no 24, yes 24
- **P11 horizon**: 2 s 25, 3 s 23
- **P11 rule**: no-far-short 5, no-queue 7, no-yield 12, yes-committed 13, yes-free 11
- **P11 wording**: Given your commitment, the 12, Taking into account the 13, Will your car have 13, Within 2 seconds from 6, Within 3 seconds from 4
- **P2-contrast answer**: E 5, N 3, S 3, W 5
- **P2-contrast wording**: According to its V2V 5, From its V2V crossing 2, Which arm is <id> 9
- **P8 answer**: left 8, opposite 8, right 8
- **P8 config**: E-left 2, E-opposite 2, E-right 2, N-left 2, N-opposite 2, N-right 2, S-left 2, S-opposite 2, S-right 2, W-left 2, W-opposite 2, W-right 2
- **P8 wording**: Approaching from E, on 1, Approaching from N, on 1, Arm E of the 1, Arm N of the 1, Arm S of the 1, Taking E as your 3, Taking N as your 2, Taking S as your 3, Taking W as your 2, You come from arm 9
- **P9 answer**: left 16, opposite 16, right 16
- **P9 config**: E-left 4, E-opposite 4, E-right 4, N-left 4, N-opposite 4, N-right 4, S-left 4, S-opposite 4, S-right 4, W-left 4, W-opposite 4, W-right 4
- **P9 id names the arm**: False 20, True 28
- **P9 wording**: <id> has announced its 6, Combine the arm you 14, Relative to the arm 10, Taking the arm you 8, Which side of your 10

## T5: scene determinate dai campi del prompt (tutte le scene candidate)

| split, orizzonte | scene | regola | quota | precisione / esito osservato |
|---|---|---|---|---|
| train 2 s | 53082 | committed | 0.047 | 0.9976 |
| train 2 s | 53082 | far-short | 0.151 | 0.9996 |
| train 2 s | 53082 | free | 0.003 | 0.956 |
| train 2 s | 53082 | queue | 0.335 | 1.0 |
| train 2 s | 53082 | undetermined | 0.454 | sì 3958, no 20139 |
| train 2 s | 53082 | yield | 0.01 | 0.9779 |
| train 3 s | 52724 | committed | 0.047 | 0.9988 |
| train 3 s | 52724 | far-short | 0.088 | 0.9918 |
| train 3 s | 52724 | free | 0.003 | 1.0 |
| train 3 s | 52724 | queue | 0.334 | 0.9999 |
| train 3 s | 52724 | undetermined | 0.519 | sì 7204, no 20142 |
| train 3 s | 52724 | yield | 0.01 | 0.9924 |
| val 2 s | 9287 | committed | 0.043 | 0.9975 |
| val 2 s | 9287 | far-short | 0.162 | 1.0 |
| val 2 s | 9287 | free | 0.002 | 1.0 |
| val 2 s | 9287 | queue | 0.347 | 1.0 |
| val 2 s | 9287 | undetermined | 0.437 | sì 714, no 3346 |
| val 2 s | 9287 | yield | 0.009 | 0.9885 |
| val 3 s | 9224 | committed | 0.043 | 1.0 |
| val 3 s | 9224 | far-short | 0.1 | 0.9924 |
| val 3 s | 9224 | free | 0.002 | 1.0 |
| val 3 s | 9224 | queue | 0.347 | 1.0 |
| val 3 s | 9224 | undetermined | 0.501 | sì 1269, no 3353 |
| val 3 s | 9224 | yield | 0.007 | 0.9853 |
| test 2 s | 11178 | committed | 0.033 | 1.0 |
| test 2 s | 11178 | far-short | 0.131 | 0.9993 |
| test 2 s | 11178 | free | 0.001 | 0.8462 |
| test 2 s | 11178 | queue | 0.446 | 1.0 |
| test 2 s | 11178 | undetermined | 0.382 | sì 648, no 3617 |
| test 2 s | 11178 | yield | 0.007 | 0.9747 |
| test 3 s | 11079 | committed | 0.034 | 1.0 |
| test 3 s | 11079 | far-short | 0.082 | 0.9945 |
| test 3 s | 11079 | free | 0.001 | 1.0 |
| test 3 s | 11079 | queue | 0.445 | 1.0 |
| test 3 s | 11079 | undetermined | 0.432 | sì 1158, no 3627 |
| test 3 s | 11079 | yield | 0.006 | 0.9857 |

## T5 del benchmark: regole e cinematica (solo analisi, il benchmark non è modificato)

- domande 150; decise dalle regole 46, giuste 46 (committed ok 20, far-short ok 6, free ok 2, queue ok 17, yield ok 1)
- indeterminate 104: la cinematica (raggiungo la linea) ne indovina 56, con 2 m di margine 62
- regole dove decidono, cinematica altrove: 0.68 (con margine di 2 m: 0.72)
