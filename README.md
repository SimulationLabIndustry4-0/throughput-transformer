# A Transformer that estimates the throughput of serial production lines

Code, trained models and an in-browser estimator for the paper

> S. Vespoli, *A Transformer that estimates the throughput of serial production lines from the processing-time
> distribution of each station*, arXiv:2612.11536 (2026). https://arxiv.org/abs/2612.11536

One Transformer reads a serial line station by station, each station described by the distribution of its
processing time and by its buffers, and estimates the throughput. The same model covers lines with finite buffers
(blocking after or before service), CONWIP lines, and lines whose machines fail, which it reads as stations whose
processing time includes the repairs.

## Try it in your browser

**https://simulationlabindustry4-0.github.io/throughput-transformer/**

The page runs the final model of the paper on your computer (nothing you enter is sent anywhere). You describe the
line, get the estimate with the disagreement of the two trained networks, and can check it with a simulation that
also runs in the browser. Two further pages explain how the model works and why, with the numbers of the paper.
The page is the `docs/` folder; to run it locally: `cd docs && python3 -m http.server 8000`, then open
http://localhost:8000/. The estimator needs an internet connection even when served locally because it downloads ONNX Runtime Web from jsDelivr.

## Use it from Python

```bash
pip install -r requirements.txt
python estimator/estimate.py line.json
```

`line.json` describes one line as on the web page, for example

```json
{"mode": "bas", "buffers": [2, 2],
 "stations": [{"family": "gamma", "mean": 10, "scv": 0.5},
              {"family": "lognormal", "mean": 12, "scv": 1.0},
              {"family": "deterministic", "mean": 9}]}
```

The modes are `bas`, `bbs`, `conwip` and `conwip_bas`; the header of `estimator/estimate.py` lists the
distribution families and their parameters. The model is reliable within the ranges of its training lines
(Section 5.1 of the paper): general lines of up to 40 stations with buffers of up to 10 places, lines with
unreliable machines of up to 60 stations with buffers of up to 40. The estimator warns when a line leaves them.

## Reproduce the paper

Everything in the paper can be rebuilt from this repository. The data are not stored here: the generator draws every
line from fixed random-number seeds, so the scripts regenerate exactly the same lines and labels.

From the repository root, generate and collect the datasets in this order. The v3 and v3b campaigns share
`data/v3/`, so collect v3 before adding the v3b test sets.

```bash
set -e
for campaign in v3 v3b v4; do
    scripts/generate.sh "$campaign"
    scripts/collect.sh "$campaign"
done
for campaign in v5 v6 v6c; do
    scripts/generate.sh "$campaign"
done
scripts/collect.sh v6c
```

Generating the four training groups of the final model and the test sets takes about 1,700 core-hours on
Intel Xeon Gold 5120 processors. The short-line controls require additional generation work. Collection takes
minutes and needs about 200 GB of RAM for the largest dataset.

| Step | Script | Cost (order of magnitude) |
| --- | --- | --- |
| Train the final model (two seeds), the reference model M<sub>gen</sub> with its ablations, and the two size controls | `scripts/train.sh v6c && scripts/train.sh v4 && scripts/train.sh v3b` | about 4 h per run on one V100 |
| Evaluate (test sets, DDX grids, ablations) | `scripts/evaluate.sh` | hours on CPU |
| Check departure times against cycle simulation (Section 3.3) | `python3 model/check_proposition.py` | CPU |
| Compare the 720 h and 7,200 h warm-ups (Section 5.1.3, after evaluation) | `python3 model/check_warmup.py run && python3 model/check_warmup.py merge` | CPU, 20 replications per line and warm-up |
| Analytical baselines (MVA, BAS decomposition, DDX, MFM) and their validation | `scripts/baselines.sh` | hours on CPU |
| Design studies (camshaft line and synthetic lines) | `scripts/design_studies.sh` | GPU minutes, CPU hours |

The scripts read the variables of `scripts/env.sh` (Python interpreter, optional Apptainer/Singularity image,
number of workers). [FILES.md](FILES.md) describes the main files. Comments in the code are partly in Italian.

The trained models are in `models/` (`seed0.pt`, `seed1.pt`, PyTorch): the final model of the paper, trained twice from
two seeds on the four groups of training lines (`scripts/train.sh v6c`). `docs/model/transformer.onnx` holds both seeds in
one ONNX graph for the web page (`tools/export_onnx.py`); its estimates match PyTorch to within 1e-6.

## License

Code: MIT ([LICENSE](LICENSE)). Trained models (`models/`, `docs/model/transformer.onnx`): CC BY 4.0
([models/LICENSE](models/LICENSE)).

## Citation

If you use the code or the models, please cite the paper:

```bibtex
@misc{Vespoli2026Transformer,
  author = {Vespoli, Silvestro},
  title  = {A Transformer that estimates the throughput of serial production lines from the processing-time distribution of each station},
  year   = {2026},
  eprint = {2612.11536},
  archivePrefix = {arXiv},
  primaryClass  = {math.OC},
  url    = {https://arxiv.org/abs/2612.11536}
}
```
