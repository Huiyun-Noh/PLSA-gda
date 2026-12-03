# A Unified Pairwise Distribution Matching Framework for Graph Domain Adaptation under Structure Shift

Code to reproduce the numerical results in the paper.

## Repository layout

```text
run.py          # Main CLI: csbm / csbm-calib / real
summarize.py    # Hyperparameter selection and result tables
methods/        # Downstream GDA backbones (a2gnn, specreg, dgsda, sagda)
models/         # PLSA, Pair-Align, StruRW, label-shift estimation, feature alignment
utils/          # Data loading, calibration, graph utilities
data/           # Datasets (not included; see "Datasets" below)
```

## Installation

```bash
conda create -n plsa python=3.9 -y
conda activate plsa
pip install -r requirements.txt
```

## Datasets

```text
data/acm/raw/        acm_docs.txt   acm_edgelist.txt   acm_labels.txt
data/dblp/raw/       dblp_docs.txt  dblp_edgelist.txt  dblp_labels.txt
data/cora_data/      good_cora_{src,tar}_data.npz   good_cora_{src,tar}_adj.npz
data/twitch/<LANG>/  musae_<LANG>_edges.csv  musae_<LANG>_features.json  musae_<LANG>_target.csv
data/airport_data/   <name>-airports.edgelist   labels-<name>-airports.txt
```

- **ACM / DBLP**: Wu et al., *Unsupervised domain adaptive graph convolutional networks*, WWW 2020.
- **Twitch**: [Twitch Social Networks](https://snap.stanford.edu/data/twitch-social-networks.html).
  Unzip `twitch.zip` inside `data/`.
- **CORA**: Bojchevski & Günnemann (2018), using the degree split from Gui et al., *GOOD: A graph
  OOD benchmark*, NeurIPS 2022.
- **Airport**: Zhu et al. (2021), [github.com/GentleZhu/EGI](https://github.com/GentleZhu/EGI/tree/main/data).
  Node features are generated synthetically as described in the paper.

## Usage

### Real-data experiments (Tables 1-4)

```bash
python run.py real --dataset acm_dblp --src acm --tar dblp
python summarize.py real_results/*.jsonl
```

`real` runs every combination of the hyperparameter grid below (Appendix B.3) for all backbones,
methods, and seeds. `summarize.py` selects, for each backbone, method, and seed, the combination
with the highest accuracy on 20% of the target nodes, and reports the accuracy on the remaining 80%.

| Flag          | Values               | Methods                  |
|---------------|----------------------|--------------------------|
| `--mmd-lam`   | 0.01, 0.1, 1.0       | all                      |
| `--lam-w`     | 0, 0.1, 1.0          | plsa, pairalign          |
| `--lam-plsa`  | 0, 0.01, 0.1, 0.5    | plsa                     |
| `--smooth-T`  | 0.1, 0.5, 1.0, 2.5   | plsa                     |
| `--lam-pair`  | 0, 0.1, 1, 10        | pairalign                |
| `--lam-blend` | 0.2, 0.6, 1.0        | plsa, pairalign, strurw  |

The other settings in the paper are

```text
Table 1  --dataset acm_dblp --src acm --tar dblp     |  --dataset acm_dblp --src dblp --tar acm
Table 2  --dataset twitch   --src DE  --tar ENGB     |  --dataset twitch   --src ENGB --tar DE
Table 3  --dataset cora     --k-labels 6             |  --dataset cora     --k-labels 8
Table 4  --dataset airport  --src usa --tar brazil   |  --dataset airport  --src usa  --tar europe
```

### Label-shift correction (Table 6)

```bash
python run.py real --dataset acm_dblp --src acm --tar dblp --label-shift
```

`--label-shift` also uses the estimated label-shift weights in feature alignment and in the
source loss of the GDA backbone (Appendix C.6).

### Synthetic experiments (Table 5, Figures 1-2)

```bash
python run.py csbm-calib                 # Table 5
python run.py csbm --mode fig1 --L 2     # Figure 1
python run.py csbm --mode fig2 --L 2     # Figure 2
python run.py csbm --mode fig2 --L 3
python summarize.py csbm_results/calib_ablation_*.jsonl
```

All experiments use fixed random seeds.

## License

MIT License, see `LICENSE`.