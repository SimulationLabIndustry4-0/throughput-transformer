# Files

Guide to the main files. The web page is in `docs/` (see the README).

## Trained models

| File | What |
| --- | --- |
| `models/seed0.pt` | Final Transformer M, seed 0 (state dict, training arguments, token normalisation); trained on `v6c.npz` |
| `models/seed1.pt` | Final Transformer M, seed 1 |

## Python estimator (`estimator/`)

| File | What |
| --- | --- |
| `estimator/estimate.py` | Command-line throughput estimate for a line described in JSON |
| `estimator/core.py` | Line validation, training-range warnings, token construction and inference with the two trained networks |
| `requirements.txt` | Python dependencies for the estimator and reproduction scripts |

## Simulator and data generator (`sim/`)

| File | What |
| --- | --- |
| `sim/maxplus.py` | Max-plus simulator of the serial line: CONWIP, BAS and BBS buffers, time window, TH/CT/WIP (numba) |
| `sim/famiglie.py` | Processing-time families parametrised by mean and SCV, sampling, quantile features of the token |
| `sim/guasti.py` | Unreliable machines (operation-dependent failures): processing times T = 1 + B·G, BBS recursion, slotted reference simulation |
| `sim/gen_v3.py` | Dataset generator for every split (grid, train, train4/5/6/6c, all test sets); one line = (split, line_id). `corner_line` draws the fourth group (train6c, test6c) |
| `sim/simpy_ref.py` | Independent SimPy model of the same line, used to validate the recursion (needs `simpy`) |
| `sim/validate_v2.py` | Validation of the simulator: SimPy departures, exact MVA, W = 1, Little |

## Training, evaluation, analyses (`model/`)

| File | What |
| --- | --- |
| `model/collect_v3.py` | Generator parquet files -> flat .npz (tokens, global features, labels, roles, held-out family) |
| `model/train_v3.py` | Training and evaluation (`--eval-only`) of the Transformer, the ablations (no position, Deep Sets, BiLSTM, GNN, GNN+m, token variants) and the MLP |
| `model/predici.py` | Predictions of a checkpoint on lines given as JSON (DDX grids, literature cases) |
| `model/conta_train.py` | Number of training lines and samples of the final model (rows with role train or grid_train of `v6c.npz`) |
| `model/estrai_righe.py` | Small CSV of the test rows of an .npz (input of `numeri_tab1.py`) |
| `model/dati_comuni.py` | Loaders of the test rows with the predictions of the final model, and of the DDX grids |
| `model/numeri_tab1.py` | Numbers of Table 1 (column M) and of Section 5.2 for the final model -> results/v6c/numeri_tab1.txt |
| `model/numeri_tab2_ddx.py` | DDX rows of Table 2, Section 5.4 and the published cases 4-6 for the final model -> results/v6c/numeri_tab2_ddx.txt |
| `model/coppie_test_bn.py` | Paired TH differences on test_bn, simulated and predicted |
| `model/analisi_v4.py` | Summary of M_gen and ablations on v4 (tables, error by K, test_bn) |
| `model/analisi_v3b.py` | Functions shared with analisi_v4 (tables, paired permutation analysis), v3b summary |
| `model/analisi_perm_v3.py` | Paired analysis of station order on test_perm / test_bn |
| `model/analisi_lstm.py` | BiLSTM ablation table -> results/v4/ablazione_lstm.txt |
| `model/analisi_gnn.py` | GNN ablation table -> results/v4/ablazione_gnn.txt |
| `model/analisi_token.py` | Token ablation table (no quantiles, 8 quantiles) |
| `model/analisi_guasti.py` | DDX grids: DDX, the final model and M<sub>gen</sub> (lattice only) against the simulated BBS throughput |
| `model/analisi_benchmark.py` | Literature transfer lines (Adwan et al.): simulation, DDX, Transformer |
| `model/floor_family.py` | Noise floor of the held-out-family rows of the general test sets |
| `model/esatta_esponenziale.py` | Exact TH of exponential BAS lines (full Markov chain), check of the BAS decomposition |
| `model/bas_stesse_linee.py` | Final model on the same BAS lines as the decomposition |
| `model/baseline_hs.py` | Approximate MVA of Hopp and Spearman for CONWIP lines, check against the source table |
| `model/baseline_bas.py` | BAS decomposition of Bierbooms, Adan and van Vuuren (2010; AOR 2013 variant) |
| `model/baseline_bas_dataset.py` | BAS decomposition on the BAS rows of the test sets |
| `model/bas_aor_dataset.py` | AOR-2013 variant on the same lines, in shards, and merge |
| `model/bas_aor_analisi.py` | AOR variant against the 2010 code on the same lines |
| `model/valida_bas.py` | BAS decomposition on the 800-case validation grid of Bierbooms et al. (simulated) |
| `model/valida_bas_varianti.py` | Variants of the BAS decomposition (second moment, conditioning) on the 800 cases |
| `model/baseline_ddx.py` | DDX decomposition (Dallery, David, Xie 1988); two-machine blocks in closed form by default |
| `model/blocco_chiuso.py` | Two-machine blocks in closed form (Gershwin 1994; Tolio, Matta, Gershwin 2002), compiled with numba; exact solution for capacities below three |
| `model/valida_forma_chiusa.py` | Closed-form blocks against the numerical Markov chains on random blocks |
| `model/check_proposition.py` | Section 3.3, paired cycle-by-cycle and recursive departure times on 400 transfer lines -> results/check_proposition.txt |
| `model/check_warmup.py` | Section 5.1.3, paired warm-up sensitivity and errors of the final model -> results/warmup/righe.csv and riassunto.txt |
| `model/valida_ddx.py` | Check of the equivalence (Proposition): slotted simulation against BBS max-plus |
| `model/verifica_g87.py` | DDX against the approximate values of Gershwin (1987), Tables III-IV |
| `model/baseline_mfm.py` | Multiple-failure-mode decomposition (Tolio-Matta 1998, Tolio-Matta-Gershwin 2002); two-machine blocks in closed form by default |
| `model/valida_mfm.py` | Validation of MFM against the published values and against DDX |
| `model/test_mfm.py` | MFM on the simulated DDX grids and literature cases |
| `model/test_guasti.py` | DDX grids (lattice, independent random grid, literature cases): BBS simulation, DDX, tokens |
| `model/test_token.py` | CPU test of the token ablation in train_v3 |
| `model/test_gnn.py` | CPU test of the GNN ablations in train_v3 |

## Design studies (`caso_buffer/`)

| File | What |
| --- | --- |
| `caso_buffer/surrogato.py` | Final model (two seeds) as batch evaluator of buffer allocations; `TH_MODEL` selects another trained model |
| `caso_buffer/simula.py` | Simulation of allocations with common random numbers (numba) |
| `caso_buffer/ricerca.py` | Local search with swaps under a fixed budget, any evaluator |
| `caso_buffer/valutatori.py` | CPU evaluators: simulation and DDX in parallel |
| `caso_buffer/linee.py` | Synthetic instances of the second study (transfer and BAS lines) |
| `caso_buffer/studio_prepara.py` | Second study: instances and starting allocations |
| `caso_buffer/studio_gpu.py` | Second study: search with the Transformer, shortlist |
| `caso_buffer/studio_cpu.py` | Second study: verification, SAA and DDX searches, final evaluation (one instance) |
| `caso_buffer/pred_soluzioni.py` | Transformer predictions on all final solutions of the second study |
| `caso_buffer/analisi_studio.py` | Second study summary (optional dual section runs only if its inputs exist) |
| `caso_buffer/verifica_surrogato.py` | Regression check: the batch evaluator reproduces `model/predici.py` on the random DDX grid |
| `caso_buffer/scenario/camme.py` | Camshaft line (Chiang, Kuo, Meerkov 2001) converted to the model; 128 repair configurations |
| `caso_buffer/scenario/prepara.py` | Camshaft: instances with static tokens |
| `caso_buffer/scenario/greedy.py` | Greedy minimum-buffer search for a TH target, any evaluator |
| `caso_buffer/scenario/gpu.py` | Camshaft: greedy paths with the Transformer, one configuration at a time (compared with the batched paths) |
| `caso_buffer/scenario/gpu_lotto.py` | Camshaft: the 128 paths advanced together, all moves in one GPU batch per step (the run timed in the paper) |
| `caso_buffer/scenario/lotto_come_metodo.py` | Camshaft: turns the batched paths into the method `v6cL`, so that the designs of Section 6 and its time come from the same run |
| `caso_buffer/scenario/cpu.py` | Camshaft: simulated pilot points, paths guided by DDX, MFM and simulation (SAA) |
| `caso_buffer/scenario/finale.py` | Camshaft: verification along the paths and final simulation of all designs |
| `caso_buffer/scenario/analisi.py` | Camshaft: final summary `riassunto.txt` and design frontiers `frontiere.csv` |
| `caso_buffer/scenario/analisi_pilota.py` | Camshaft: errors of Transformer, DDX and MFM on the pilot points |
| `caso_buffer/scenario/controllo_fonte.py` | Camshaft: check of the conversion with the source cycle times |

## Scripts (`scripts/`)

| File | What |
| --- | --- |
| `scripts/env.sh` | Common settings: `PYTHON`, optional `CONTAINER` / `GPU_CONTAINER` / `RUNTIME`, `WORKERS`, one thread per process, numba cache outside the repo |
| `scripts/generate.sh` | Generates a campaign (v3, v3b, v4, v5, v6, v6c) from its block list, optionally split in TASK/NTASKS; links earlier splits as in the paper |
| `scripts/collect.sh` | Collects a campaign into its .npz (v3.npz, v3b.npz + v3bim.npz, v4.npz, v6c.npz = data of the final model) |
| `scripts/train.sh` | Training runs by group: v6c (final model, 2 seeds), v4 (M_gen and ablations), v3b (3.44 M and 17.9 M parameter controls) |
| `scripts/evaluate.sh` | Final model on the test rows (trained or published weights) and Table 1 numbers, DDX grids (simulation, DDX, Transformer, MFM) and Table 2 numbers, ablation analyses |
| `scripts/baselines.sh` | Hopp-Spearman MVA, BAS decomposition and its validation, DDX against Gershwin (1987), MFM validation |
| `scripts/design_studies.sh` | Camshaft scenario (GPU and CPU parts) and second study |
| `scripts/blocks/v3.txt`, `v3b.txt`, `v4.txt`, `v5.txt`, `v6.txt`, `v6c.txt` | Block lists `split start count reps` used to generate each dataset |

## Web page (`docs/`) and tools

| File | What |
| --- | --- |
| `docs/index.html`, `how.html`, `why.html` | The estimator and two explanatory pages, in English and Italian |
| `docs/js/app.js` | Estimator controls, token explorer and results |
| `docs/js/data.js`, `i18n.js` | Presets, training ranges, accuracy tables and bilingual interface text |
| `docs/js/how.js`, `why.js`, `charts.js` | Interactive examples and charts on the explanatory pages |
| `docs/css/style.css` | Styles for the three pages |
| `docs/img/fig_architettura.png` | Model architecture diagram (Figure 4 of the paper) |
| `docs/js/core.js` | Station validation, quantile tokens (seeded sampling), max-plus recursion, as in the Python code |
| `docs/js/backend.js`, `browser.js`, `simworker.js` | Estimate with ONNX Runtime Web, verification simulation in a Web Worker |
| `docs/model/transformer.onnx` | The two seeds of the final model in one ONNX graph (normalisation inside) |
| `tools/export_onnx.py` | Export of `models/seed*.pt` to `docs/model/transformer.onnx` |
| `model/network.py` | The Transformer and its attention block, standalone |
