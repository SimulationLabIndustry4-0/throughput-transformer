// Estimator presets, training ranges, accuracy tables and English messages.
export default {
"families": [
"exponential",
"gamma",
"erlang",
"lognormal",
"weibull",
"deterministic",
"near_det",
"bimodal",
"uniform",
"failure",
"samples"
],
"train": {
"K": [
2,
60
],
"t_rel_min": 0.4,
"W_over_W0": [
0.1,
3.0
],
"bas_b": [
0,
40
],
"bbs_N": [
1,
40
],
"scv": {
"gamma": [
0.02,
2.5
],
"lognormal": [
0.02,
2.5
],
"weibull": [
0.02,
2.5
]
},
"erlang_k": [
2,
10
],
"bimodal": {
"w": [
0.05,
0.5
],
"ratio": [
2.0,
6.0
],
"scv_c": [
0.01,
0.2
]
},
"failure": {
"r": [
0.01,
0.5
],
"e": [
0.6,
0.99
],
"p": [
0.0001,
0.34
]
},
"uniform_scv": [
0.0009,
0.30250000000000005
]
},
"limits": {
"K_MAX": 100,
"MAX_SAMPLES_STATION": 20000,
"MAX_SAMPLES_TOTAL": 200000,
"MIN_SAMPLES_STATION": 32,
"W_MAX": 2000,
"BUF_MAX": 1000
},
"presets": [
{
"id": "adwan4",
"name": "Published line with exact TH: case 4 of Adwan et al. (2026)",
"note": "Three identical unreliable machines, p = 0.002, r = 0.05, N = 5, 5. Exact throughput 0.899 parts per cycle, computed from the Markov chain of the line.",
"unit": "cycle",
"mode": "bbs",
"W": 0,
"buffers": [
5,
5
],
"stations": [
{
"family": "failure",
"c": 1.0,
"p": 0.002,
"r": 0.05
},
{
"family": "failure",
"c": 1.0,
"p": 0.002,
"r": 0.05
},
{
"family": "failure",
"c": 1.0,
"p": 0.002,
"r": 0.05
}
],
"reference": 0.899,
"name_it": "Linea pubblicata con TH esatto: caso 4 di Adwan et al. (2026)",
"note_it": "Tre macchine inaffidabili uguali, p = 0,002, r = 0,05, N = 5, 5. Throughput esatto 0,899 pezzi per ciclo, calcolato con la catena di Markov della linea."
},
{
"id": "adwan5",
"name": "Published line with exact TH: case 5 of Adwan et al. (2026)",
"note": "p = 0.01, 0.013, 0.007. r = 0.07, 0.10, 0.05. N = 10, 10. Exact throughput 0.754 parts per cycle, computed from the Markov chain of the line.",
"unit": "cycle",
"mode": "bbs",
"W": 0,
"buffers": [
10,
10
],
"stations": [
{
"family": "failure",
"c": 1.0,
"p": 0.01,
"r": 0.07
},
{
"family": "failure",
"c": 1.0,
"p": 0.013,
"r": 0.1
},
{
"family": "failure",
"c": 1.0,
"p": 0.007,
"r": 0.05
}
],
"reference": 0.754,
"name_it": "Linea pubblicata con TH esatto: caso 5 di Adwan et al. (2026)",
"note_it": "p = 0,01, 0,013, 0,007. r = 0,07, 0,10, 0,05. N = 10, 10. Throughput esatto 0,754 pezzi per ciclo, calcolato con la catena di Markov della linea."
},
{
"id": "conwip_grid",
"name": "Balanced CONWIP line, gamma times",
"note": "Ten identical gamma stations, mean 10 min, alpha = 2 (SCV 0.5), unlimited buffers, W = 10 cards.",
"unit": "min",
"mode": "conwip",
"W": 10,
"buffers": [],
"stations": [
{
"family": "gamma",
"mean": 10,
"scv": 0.5
},
{
"family": "gamma",
"mean": 10,
"scv": 0.5
},
{
"family": "gamma",
"mean": 10,
"scv": 0.5
},
{
"family": "gamma",
"mean": 10,
"scv": 0.5
},
{
"family": "gamma",
"mean": 10,
"scv": 0.5
},
{
"family": "gamma",
"mean": 10,
"scv": 0.5
},
{
"family": "gamma",
"mean": 10,
"scv": 0.5
},
{
"family": "gamma",
"mean": 10,
"scv": 0.5
},
{
"family": "gamma",
"mean": 10,
"scv": 0.5
},
{
"family": "gamma",
"mean": 10,
"scv": 0.5
}
],
"name_it": "Linea CONWIP bilanciata, tempi gamma",
"note_it": "Dieci stazioni gamma uguali, media 10 min, alfa = 2 (SCV 0,5), buffer illimitati, W = 10 cartellini."
},
{
"id": "mixed_bas",
"name": "Unbalanced BAS line, six families",
"note": "Different distribution at each station, small buffers (b = waiting places, the downstream machine excluded).",
"unit": "min",
"mode": "bas",
"W": 0,
"buffers": [
2,
0,
3,
1,
4
],
"stations": [
{
"family": "lognormal",
"mean": 8,
"scv": 0.6
},
{
"family": "weibull",
"mean": 9,
"scv": 0.3
},
{
"family": "gamma",
"mean": 10,
"scv": 1.2
},
{
"family": "bimodal",
"mean": 7,
"w": 0.2,
"ratio": 3,
"scv_c": 0.05
},
{
"family": "erlang",
"mean": 8.5,
"k": 4
},
{
"family": "exponential",
"mean": 6
}
],
"name_it": "Linea BAS sbilanciata, sei famiglie",
"note_it": "Una distribuzione diversa in ogni stazione, buffer piccoli (b = posti di attesa, esclusa la macchina a valle)."
},
{
"id": "conwip_bas",
"name": "CONWIP with finite buffers",
"note": "Eight stations, W = 12 cards and two waiting places between stations.",
"unit": "min",
"mode": "conwip_bas",
"W": 12,
"buffers": [
2,
2,
2,
2,
2,
2,
2
],
"stations": [
{
"family": "gamma",
"mean": 7,
"scv": 0.5
},
{
"family": "gamma",
"mean": 9,
"scv": 1.0
},
{
"family": "gamma",
"mean": 6,
"scv": 0.3
},
{
"family": "gamma",
"mean": 10,
"scv": 0.8
},
{
"family": "gamma",
"mean": 8,
"scv": 1.5
},
{
"family": "gamma",
"mean": 9.5,
"scv": 0.4
},
{
"family": "gamma",
"mean": 7.5,
"scv": 0.6
},
{
"family": "gamma",
"mean": 8,
"scv": 1.0
}
],
"name_it": "CONWIP con buffer finiti",
"note_it": "Otto stazioni, W = 12 cartellini e due posti di attesa fra una stazione e l'altra."
},
{
"id": "transfer20",
"name": "Transfer line, 20 different unreliable machines",
"note": "Common base time of one cycle. Repair probabilities 0.03-0.12, isolated efficiencies 0.87-0.95, capacities N = 8 (blocking before service, the line model of DDX).",
"unit": "cycle",
"mode": "bbs",
"W": 0,
"buffers": [
8,
8,
8,
8,
8,
8,
8,
8,
8,
8,
8,
8,
8,
8,
8,
8,
8,
8,
8
],
"stations": [
{
"family": "failure",
"c": 1.0,
"p": 0.00333,
"r": 0.03
},
{
"family": "failure",
"c": 1.0,
"p": 0.00376,
"r": 0.05
},
{
"family": "failure",
"c": 1.0,
"p": 0.01091,
"r": 0.08
},
{
"family": "failure",
"c": 1.0,
"p": 0.01043,
"r": 0.12
},
{
"family": "failure",
"c": 1.0,
"p": 0.00316,
"r": 0.06
},
{
"family": "failure",
"c": 1.0,
"p": 0.00444,
"r": 0.04
},
{
"family": "failure",
"c": 1.0,
"p": 0.01494,
"r": 0.1
},
{
"family": "failure",
"c": 1.0,
"p": 0.00447,
"r": 0.07
},
{
"family": "failure",
"c": 1.0,
"p": 0.00495,
"r": 0.05
},
{
"family": "failure",
"c": 1.0,
"p": 0.01112,
"r": 0.09
},
{
"family": "failure",
"c": 1.0,
"p": 0.00301,
"r": 0.04
},
{
"family": "failure",
"c": 1.0,
"p": 0.00667,
"r": 0.06
},
{
"family": "failure",
"c": 1.0,
"p": 0.00957,
"r": 0.11
},
{
"family": "failure",
"c": 1.0,
"p": 0.00682,
"r": 0.05
},
{
"family": "failure",
"c": 1.0,
"p": 0.00511,
"r": 0.08
},
{
"family": "failure",
"c": 1.0,
"p": 0.00297,
"r": 0.03
},
{
"family": "failure",
"c": 1.0,
"p": 0.00778,
"r": 0.07
},
{
"family": "failure",
"c": 1.0,
"p": 0.00753,
"r": 0.1
},
{
"family": "failure",
"c": 1.0,
"p": 0.00742,
"r": 0.06
},
{
"family": "failure",
"c": 1.0,
"p": 0.00435,
"r": 0.05
}
],
"name_it": "Transfer line, 20 macchine inaffidabili diverse",
"note_it": "Tempo base comune di un ciclo. Probabilità di riparazione 0,03-0,12, efficienze isolate 0,87-0,95, capacità N = 8 (blocco prima della lavorazione, il modello di linea della DDX)."
},
{
"id": "long50",
"name": "Long BAS line, 50 stations",
"note": "Mixed families, bottleneck at station 25, two waiting places everywhere. No general line in training has more than 40 stations (lines with unreliable machines reach 60). On general test lines of 41–80 stations the mean error is 0.08% (the paper, Table 1).",
"unit": "min",
"mode": "bas",
"W": 0,
"buffers": [
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2,
2
],
"stations": [
{
"family": "lognormal",
"mean": 6.5,
"scv": 0.3
},
{
"family": "gamma",
"mean": 8.6,
"scv": 0.6
},
{
"family": "weibull",
"mean": 7.4,
"scv": 0.8
},
{
"family": "exponential",
"mean": 9.5
},
{
"family": "gamma",
"mean": 8.3,
"scv": 0.25
},
{
"family": "lognormal",
"mean": 7.1,
"scv": 0.3
},
{
"family": "gamma",
"mean": 9.2,
"scv": 0.6
},
{
"family": "weibull",
"mean": 8.0,
"scv": 0.8
},
{
"family": "exponential",
"mean": 6.8
},
{
"family": "gamma",
"mean": 8.9,
"scv": 0.25
},
{
"family": "lognormal",
"mean": 7.7,
"scv": 0.3
},
{
"family": "gamma",
"mean": 6.5,
"scv": 0.6
},
{
"family": "weibull",
"mean": 8.6,
"scv": 0.8
},
{
"family": "exponential",
"mean": 7.4
},
{
"family": "gamma",
"mean": 9.5,
"scv": 0.25
},
{
"family": "lognormal",
"mean": 8.3,
"scv": 0.3
},
{
"family": "gamma",
"mean": 7.1,
"scv": 0.6
},
{
"family": "weibull",
"mean": 9.2,
"scv": 0.8
},
{
"family": "exponential",
"mean": 8.0
},
{
"family": "gamma",
"mean": 6.8,
"scv": 0.25
},
{
"family": "lognormal",
"mean": 8.9,
"scv": 0.3
},
{
"family": "gamma",
"mean": 7.7,
"scv": 0.6
},
{
"family": "weibull",
"mean": 6.5,
"scv": 0.8
},
{
"family": "exponential",
"mean": 8.6
},
{
"family": "gamma",
"mean": 10.0,
"scv": 0.25
},
{
"family": "lognormal",
"mean": 9.5,
"scv": 0.3
},
{
"family": "gamma",
"mean": 8.3,
"scv": 0.6
},
{
"family": "weibull",
"mean": 7.1,
"scv": 0.8
},
{
"family": "exponential",
"mean": 9.2
},
{
"family": "gamma",
"mean": 8.0,
"scv": 0.25
},
{
"family": "lognormal",
"mean": 6.8,
"scv": 0.3
},
{
"family": "gamma",
"mean": 8.9,
"scv": 0.6
},
{
"family": "weibull",
"mean": 7.7,
"scv": 0.8
},
{
"family": "exponential",
"mean": 6.5
},
{
"family": "gamma",
"mean": 8.6,
"scv": 0.25
},
{
"family": "lognormal",
"mean": 7.4,
"scv": 0.3
},
{
"family": "gamma",
"mean": 9.5,
"scv": 0.6
},
{
"family": "weibull",
"mean": 8.3,
"scv": 0.8
},
{
"family": "exponential",
"mean": 7.1
},
{
"family": "gamma",
"mean": 9.2,
"scv": 0.25
},
{
"family": "lognormal",
"mean": 8.0,
"scv": 0.3
},
{
"family": "gamma",
"mean": 6.8,
"scv": 0.6
},
{
"family": "weibull",
"mean": 8.9,
"scv": 0.8
},
{
"family": "exponential",
"mean": 7.7
},
{
"family": "gamma",
"mean": 6.5,
"scv": 0.25
},
{
"family": "lognormal",
"mean": 8.6,
"scv": 0.3
},
{
"family": "gamma",
"mean": 7.4,
"scv": 0.6
},
{
"family": "weibull",
"mean": 9.5,
"scv": 0.8
},
{
"family": "exponential",
"mean": 8.3
},
{
"family": "gamma",
"mean": 7.1,
"scv": 0.25
}
],
"name_it": "Linea BAS lunga, 50 stazioni",
"note_it": "Famiglie miste, collo di bottiglia alla stazione 25, due posti di attesa ovunque. In addestramento nessuna linea generale supera le 40 stazioni (le linee con macchine inaffidabili arrivano a 60). Sulle linee generali di prova da 41 a 80 stazioni l'errore medio è 0,08% (l'articolo, Tab. 1)."
}
],
"accuracy": {
"en": {
"source": "The paper, Tables 1 and 2. MAPE in %, mean of the errors of the two seeds of the final model.",
"main": [
[
"Unseen lines, general times",
"2-4",
0.035,
0.061
],
[
"Unseen lines, general times",
"5-20",
0.033,
0.056
],
[
"Unseen lines, general times",
"21-40",
0.031,
0.054
],
[
"Unseen lines, general times (longer than the general training lines)",
"41-80",
0.029,
0.077
],
[
"Unseen lines, general times (longer than every training line)",
"81-100",
0.028,
0.137
],
[
"Lines with the held-out family (uniform)",
"2-40",
0.027,
0.064
],
[
"Balanced CONWIP lines, gamma times (48 held-out pairs of shape and length)",
"5-15",
0.022,
0.025
],
[
"Mixed lines with BBS and failures",
"2-40",
0.156,
0.231
],
[
"Mixed lines with transfer lines",
"2-80",
0.137,
0.206
],
[
"Unseen transfer lines like those of the fourth training group (BBS, buffers of 1-4 places, long repairs)",
"2-60",
0.148,
0.172
]
],
"baselines": [
[
"CONWIP, K 5-20",
"approximate MVA (Hopp & Spearman)",
5.42,
0.045
],
[
"CONWIP, K 21-40",
"approximate MVA (Hopp & Spearman)",
5.68,
0.038
],
[
"BAS, K 2-4",
"decomposition (Bierbooms et al. 2013)",
0.65,
0.067
],
[
"BAS, K 5-20",
"decomposition (Bierbooms et al. 2013)",
1.25,
0.093
],
[
"BAS, K 21-40",
"decomposition (Bierbooms et al. 2013)",
1.63,
0.112
],
[
"Transfer lines, held-out random grid, K 3-80 (500 lines)",
"DDX / MFM",
"4.70 / 4.12",
0.161
],
[
"Transfer lines, lattice grid, K 3-40 (600 lines)",
"DDX / MFM",
"2.15 / 1.98",
0.131
],
[
"Three-machine grid (98 lines)",
"DDX = MFM",
0.04,
0.204
]
],
"notes": [
"Labels are simulated with 20 replications for every test set (3 replications of 2 million parts for the three grids of transfer lines). The floor is the MAPE that a model returning the exact throughput would still show, because of the noise of the labels.",
"Three-machine grid: in nearly all of its lines one machine has an efficiency below 0.6, outside the training range. There the decompositions are more accurate than the model.",
"Three published three-machine transfer lines (cases 4–6 of Adwan et al. 2026), against the throughput of their Markov chain: the largest error is 0.06% for the model, 0.08% for DDX and 0.04% for MFM (the paper, Section 5.4).",
"On a V100 GPU the model takes about 0.03 ms per line in large batches and about 1 ms when lines are evaluated one at a time (the paper, Sections 6 and 7). On this page the network runs in your browser (WebAssembly), and the time of each estimate depends on the device."
]
},
"it": {
"source": "L'articolo, Tab. 1 e 2. MAPE in %, media degli errori dei due semi del modello finale.",
"main": [
[
"Linee mai viste, tempi generali",
"2-4",
0.035,
0.061
],
[
"Linee mai viste, tempi generali",
"5-20",
0.033,
0.056
],
[
"Linee mai viste, tempi generali",
"21-40",
0.031,
0.054
],
[
"Linee mai viste, tempi generali (più lunghe delle linee generali di addestramento)",
"41-80",
0.029,
0.077
],
[
"Linee mai viste, tempi generali (più lunghe di ogni linea di addestramento)",
"81-100",
0.028,
0.137
],
[
"Linee con la famiglia esclusa (uniforme)",
"2-40",
0.027,
0.064
],
[
"Linee CONWIP bilanciate, tempi gamma (48 coppie di forma e lunghezza escluse dall'addestramento)",
"5-15",
0.022,
0.025
],
[
"Linee miste con BBS e guasti",
"2-40",
0.156,
0.231
],
[
"Linee miste con transfer line",
"2-80",
0.137,
0.206
],
[
"Transfer line mai viste come quelle del quarto gruppo di addestramento (BBS, buffer da 1 a 4 posti, riparazioni lunghe)",
"2-60",
0.148,
0.172
]
],
"baselines": [
[
"CONWIP, K 5-20",
"MVA approssimata (Hopp & Spearman)",
5.42,
0.045
],
[
"CONWIP, K 21-40",
"MVA approssimata (Hopp & Spearman)",
5.68,
0.038
],
[
"BAS, K 2-4",
"decomposizione (Bierbooms et al. 2013)",
0.65,
0.067
],
[
"BAS, K 5-20",
"decomposizione (Bierbooms et al. 2013)",
1.25,
0.093
],
[
"BAS, K 21-40",
"decomposizione (Bierbooms et al. 2013)",
1.63,
0.112
],
[
"Transfer line, griglia casuale tenuta da parte, K 3-80 (500 linee)",
"DDX / MFM",
"4.70 / 4.12",
0.161
],
[
"Transfer line, griglia a reticolo, K 3-40 (600 linee)",
"DDX / MFM",
"2.15 / 1.98",
0.131
],
[
"Griglia a tre macchine (98 linee)",
"DDX = MFM",
0.04,
0.204
]
],
"notes": [
"Le etichette sono simulate con 20 repliche per ogni insieme di test (3 repliche da 2 milioni di pezzi per le tre griglie di transfer line). Il pavimento è la MAPE che mostrerebbe anche un modello che restituisse il throughput esatto, a causa del rumore delle etichette.",
"Griglia a tre macchine: in quasi tutte le sue linee una macchina ha efficienza sotto 0,6, fuori dal campo di addestramento. Lì le decomposizioni sono più precise del modello.",
"Tre transfer line pubblicate di tre macchine (casi 4–6 di Adwan et al. 2026), rispetto al throughput della loro catena di Markov: l'errore massimo è 0,06% per il modello, 0,08% per la DDX e 0,04% per la MFM (l'articolo, Sez. 5.4).",
"Su una GPU V100 il modello impiega circa 0,03 ms per linea in grandi lotti e circa 1 ms quando le linee sono valutate una alla volta (l'articolo, Sez. 6 e 7). In questa pagina la rete gira nel tuo browser (WebAssembly) e il tempo di ogni stima dipende dal dispositivo."
]
}
},
"bands": {
"n": 63390,
"sets": [
"test_short",
"test_iid",
"test_long",
"test_xlong",
"test_xxlong",
"test_iid_family",
"test_xxlong_family",
"test5",
"test6",
"test6_family",
"grid_test"
],
"p50": 0.024758363142609596,
"p90": 0.15436691045761108,
"p99": 0.5592990517616272,
"mean_error_all": 0.07846464870356787,
"bands": [
{
"name": "low",
"lo": 0,
"hi": 0.15436691045761108,
"mean_error": 0.06345787703811645,
"p95_error": 0.20473387054815717
},
{
"name": "elevated",
"lo": 0.15436691045761108,
"hi": 0.5592990517616272,
"mean_error": 0.19713582379524247,
"p95_error": 0.5967099923875855
},
{
"name": "high",
"lo": 0.5592990517616272,
"hi": null,
"mean_error": 0.3610076713970477,
"p95_error": 0.9864730876704949
}
]
},
"feat_st": [
"log1p_q00",
"log1p_q01",
"log1p_q02",
"log1p_q03",
"log1p_q04",
"log1p_q05",
"log1p_q06",
"log1p_q07",
"log1p_q08",
"log1p_q09",
"log1p_q10",
"log1p_q11",
"log1p_q12",
"log1p_q13",
"log1p_q14",
"log1p_q15",
"t_rel",
"log1p_scv",
"log1p_b_up",
"unl_up",
"log1p_b_down",
"unl_down",
"rel_pos",
"is_first",
"is_last"
],
"feat_gl": [
"log_W",
"W_over_K",
"W_over_W0",
"conwip",
"log_K",
"W0_over_K",
"finite_buf",
"bbs"
],
"n_params": 3435265,
"norm": {
"tok_mu": [
0.41286933422088623,
0.41286933422088623,
0.41286933422088623,
0.41286933422088623,
0.41286933422088623,
0.41286933422088623,
0.41286933422088623,
0.4128715693950653,
0.41293397545814514,
0.4132404029369354,
0.4142192006111145,
0.4173177182674408,
0.4285165071487427,
0.5187454223632812,
0.613503634929657,
0.8257530927658081,
0.41286933422088623,
0.7291795611381531,
1.4321168661117554,
0.2690204083919525,
1.4321168661117554,
0.2690204083919525,
0.41286933422088623,
0.042374756187200546,
0.042374756187200546
],
"tok_sd": [
0.20951534807682037,
0.19303441047668457,
0.18237175047397614,
0.17623668909072876,
0.17409832775592804,
0.17594197392463684,
0.18238450586795807,
0.19214537739753723,
0.21017850935459137,
0.22781965136528015,
0.23533160984516144,
0.28249096870422363,
0.32232344150543213,
0.3061448931694031,
0.3216516673564911,
0.3879154324531555,
0.4467022120952606,
0.8378608822822571,
1.1181666851043701,
0.38263484835624695,
1.1181668043136597,
0.38263484835624695,
0.2983441948890686,
0.19621339440345764,
0.19621339440345764
],
"g_mu": [
1.4173084497451782,
0.48816195130348206,
0.6073250770568848,
0.6689523458480835,
2.8979148864746094,
0.814324676990509,
0.5506616830825806,
0.1612367480993271
],
"g_sd": [
1.372597336769104,
0.636342465877533,
0.7722945809364319,
0.4712129533290863,
0.7837827205657959,
0.1314799189567566,
0.49352309107780457,
0.37031352519989014
]
},
"msg": {
"missing_param": "missing parameter '{key}'",
"not_number": "parameter '{key}' is not a number",
"not_finite": "parameter '{key}' is not finite",
"not_integer": "parameter '{key}' must be an integer",
"below": "parameter '{key}' = {v:g} is below {lo:g}",
"above": "parameter '{key}' = {v:g} is above {hi:g}",
"station_object": "station must be an object",
"unknown_family": "unknown family '{fam}'",
"samples_list": "samples must be a list of numbers",
"samples_count": "a station needs {lo}-{hi} samples (got {n})",
"samples_numbers": "samples must be numbers",
"samples_finite": "samples must be finite and non-negative",
"samples_zero": "samples have zero mean",
"weibull_scv": "Weibull SCV must be in 0.005-20",
"request_object": "request must be an object",
"mode_invalid": "mode must be one of {modes}",
"stations_count": "a line needs 2-{kmax} stations",
"station_error": "station {station}: {detail}",
"samples_total": "more than {max} samples in total",
"buffers_count": "give {n} buffers (one between each pair of stations)",
"buffers_error": "buffers: {detail} (BBS capacities N >= 1, BAS waiting places b >= 0)",
"w_few_samples": "only {n} samples: the 16 quantiles of the token are rough",
"w_samples_scv": "SCV {scv:.2f} above 2.5, the largest SCV of the general families in training",
"w_fail_r": "repair probability r = {r:g} outside the training range {lo:g}-{hi:g}",
"w_fail_e_low": "isolated efficiency r/(r+p) = {e:.3f} below {lo:g}, the smallest in training",
"w_fail_e_high": "isolated efficiency {e:.4f} is above the efficiency range of the common-base-time transfer lines in training (maximum {hi:g})",
"w_scv": "{fam} SCV {scv:g} outside the training range {lo:g}-{hi:g}",
"w_erlang": "Erlang k = {k} outside the training range {lo}-{hi}",
"w_bimodal": "bimodal {key} = {v:g} outside the training range {lo:g}-{hi:g}",
"w_uniform": "uniform family: held out from training (tested as an unseen family)",
"w_uniform_scv": "uniform SCV {scv:g} outside the tested range {lo:.4f}-{hi:.4f}",
"at_station": "station {station}: {detail}",
"at_stations": "stations {stations} ({n}): {detail}",
"w_buffer_one": "buffer after station {stations} outside the training range {lo}-{hi}",
"w_buffer_many": "buffers after stations {stations} outside the training range {lo}-{hi}",
"w_K": "K = {K} stations: beyond the training range for this kind of line (K ≤ {kmax}). For general reliable lines, Table 1 reports a MAPE of about 0.06% at K ≤ 40, 0.08% at 41–80 and 0.14% at 81–100",
"w_lowmean_one": "station {stations}: mean time below 40% of the bottleneck's (in training ≥ 40%)",
"w_lowmean_many": "stations {stations}: mean time below 40% of the bottleneck's (in training ≥ 40%)",
"w_W": "W / W0 = {r:.2f} outside the training range {lo:g}-{hi:g} (W0 = Σ E[T_i] / max E[T_i] = {W0:.2f})",
"sim_k": "simulation is limited to {kmax} stations",
"sim_timeout": "simulation stopped after {s} s",
"sim_failed": "simulation failed: {detail}",
"sim_cancelled": "simulation stopped"
},
"q_levels": [
0.03125,
0.09375,
0.15625,
0.21875,
0.28125,
0.34375,
0.40625,
0.46875,
0.53125,
0.59375,
0.65625,
0.71875,
0.78125,
0.84375,
0.90625,
0.96875
],
"n_samples_q": 100000,
"t975": {
"1": 12.706204736174694,
"2": 4.302652729749462,
"3": 3.1824463052837078,
"4": 2.7764451051977934,
"5": 2.5705818356363146,
"6": 2.4469118511449786,
"7": 2.364624251592784,
"8": 2.306004135204166,
"9": 2.262157162798205,
"10": 2.228138851986274,
"11": 2.200985160091639,
"12": 2.1788128296672284,
"13": 2.1603686564627913,
"14": 2.144786687917804,
"15": 2.131449545559776,
"16": 2.1199052992212546,
"17": 2.1098155778333156,
"18": 2.1009220402410382,
"19": 2.0930240544083087,
"20": 2.085963447265864,
"21": 2.0796138447276795,
"22": 2.0738730679040254,
"23": 2.0686576104190486,
"24": 2.0638985616280245,
"25": 2.0595385527532972,
"26": 2.0555294386428735,
"27": 2.0518305164802846,
"28": 2.0484071417952454,
"29": 2.045229642132703,
"30": 2.0422724563012378,
"31": 2.039513446396408,
"32": 2.0369333434601016,
"33": 2.0345152974493383,
"34": 2.0322445093177186,
"35": 2.030107928250343,
"36": 2.0280940009804502,
"37": 2.0261924630291093,
"38": 2.0243941639119694,
"39": 2.022690920036761,
"40": 2.021075390306273,
"41": 2.019540970441376,
"42": 2.0180817028184443,
"43": 2.016692199227824,
"44": 2.0153675744437636,
"45": 2.014103388880846,
"46": 2.012895598919429,
"47": 2.0117405137297655,
"48": 2.010634757624232,
"49": 2.0095752371292392,
"50": 2.008559112100761,
"51": 2.007583770315836,
"52": 2.006646805061688,
"53": 2.0057459953178687,
"54": 2.0048792881880564,
"55": 2.0040447832891455,
"56": 2.003240718847872,
"57": 2.002465459291007,
"58": 2.0017174841452356,
"59": 2.000995378088267,
"60": 2.0002978220142604,
"61": 1.999623584994939,
"62": 1.9989715170333788,
"63": 1.998340542520741,
"64": 1.997729654317693,
"65": 1.9971379083920038,
"66": 1.9965644189523117,
"67": 1.996008354025296,
"68": 1.9954689314298435,
"69": 1.9949454151072374,
"70": 1.994437111771186,
"71": 1.9939433678456255,
"72": 1.9934635666618719,
"73": 1.992997125889855,
"74": 1.992543495180932,
"75": 1.9921021540022417,
"76": 1.9916726096446642,
"77": 1.9912543953883846,
"78": 1.9908470688116906,
"79": 1.9904502102301285,
"80": 1.990063421254446,
"81": 1.9896863234569029,
"82": 1.989318557136572,
"83": 1.9889597801751624,
"84": 1.9886096669757083,
"85": 1.9882679074772216,
"86": 1.98793420623902,
"87": 1.9876082815890708,
"88": 1.9872898648311692,
"89": 1.986978699506281,
"90": 1.9866745407037683,
"91": 1.9863771544186177,
"92": 1.98608631695113,
"93": 1.9858018143458227,
"94": 1.985523441866604,
"95": 1.9852510035054978,
"96": 1.984984311522457,
"97": 1.9847231860139845,
"98": 1.9844674545084815,
"99": 1.9842169515864174
}
};
