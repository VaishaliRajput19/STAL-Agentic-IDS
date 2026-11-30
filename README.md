# STAL: A Hybrid Agentic AI Framework for Zero-Day Threat Detection and Explainable Response

Code and results for the paper

> **A Hybrid Agentic AI Framework for Zero-Day Threat Detection and Explainable Response.**
> Vaishali Rajput, Pranav M. Pawar, Mithun Mukherjee, and Raja Muthalagu (BITS Pilani, Dubai Campus). COMSNETS 2027 Workshop on Cybersecurity and Privacy (CSP), 2027.

STAL is an intrusion detection system organized as a **Sense–Think–Act–Learn** loop:

- **Sense:** flow features are cleaned, de-duplicated, log-transformed and standardized.
- **Think:** an XGBoost classifier and a k-nearest-neighbor (kNN) novelty agent score each flow. Both scores are mapped to percentiles of benign traffic and fused by a maximum rule (**Hybrid-kNN**). A local LLM (Qwen2.5-7B-Instruct) explains each decision from deterministically verified facts.
- **Act:** a tiered policy maps the fused risk to **Normal, Monitor, Alert, or Block**, with thresholds set to about 5%, 1% and 0.1% benign false-positive rates.
- **Learn:** analyst verdicts on escalated flows retrain the classifier and update the kNN benign reference set.

Evaluation uses CICIDS2017 and CIC-IoT-2023 with a leave-one-family-out **zero-day protocol**: each attack family is withheld from training and used only for testing.

## Repository layout

```
run_all.py              entry point: known-attack CV, zero-day, Learn phase, tables, figures
stal/
  data.py               loading, attack-family mapping, cleaning, de-duplication
  models.py             preprocessing, classifiers, Isolation Forest, kNN agent,
                        benign-percentile calibration, fusion, tiered policy
  experiments.py        known-attack (5-fold CV) and zero-day (leave-one-family-out) protocols
  learn.py              Learn phase: simulated analyst feedback and retraining
  metrics.py            metric definitions (ZD Recall, ZD Detection, ZD AUC, ...)
  tables.py, plots.py   result tables (LaTeX/Markdown) and figures
llm_agent/
  agent.py              reasoning agent: prompts P1, P2, P3 and the Ollama client
  evaluate.py           runs prompt P1
  evaluate_v2.py        runs prompts P2/P3 and the automatic checks of Table V
tools/
  stats.py              hierarchical bootstrap CI and Wilcoxon test (paper Section V)
  plot_fig3.py          paper Fig. 3 (ZD Detection per held-out family)
  make_synthetic.py     synthetic data for the smoke test
configs/                one configuration per experiment (see below)
results/                the results reported in the paper (see below)
```

## Setup

The results were produced with Python 3.13; exact library versions are recorded in `results/*/run_info_*.json`. The reasoning-agent latencies in the paper were measured on an Intel Core i7-12700 CPU with 16 GB RAM, without a GPU.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The reasoning agent runs locally through [Ollama](https://ollama.com), so no traffic data leaves the machine:

```bash
ollama pull qwen2.5:7b-instruct
ollama serve
```

## Data

The datasets are not included. Download them and place the CSV files as follows (or edit `files:` in the configs):

| Dataset | Source | Folder |
|---|---|---|
| CICIDS2017 | [UNB CIC, CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html): `MachineLearningCVE` CSV files | `data/CICIDS2017/*.csv` |
| CIC-IoT-2023 | [Kaggle CSV distribution](https://www.kaggle.com/datasets/madhavmalhotra/unb-cic-iot-dataset) of [CIC-IoT-2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) | `data/CICIoT2023/*.csv` |

For CICIDS2017, the pipeline subsamples benign flows to 25%, caps each attack family at 50,000 flows, and removes duplicate and label-conflicting flows before any split. This leaves 373,477 flows with 77 features. For CIC-IoT-2023, each family is capped at 20,000 flows, giving 63,634 flows with 46 features (238,687 rows read). `results/*/run_info_*.json` records these counts, so you can check that your copy of the data matches.

## Quick check (2 minutes, synthetic data)

```bash
python tools/make_synthetic.py
python run_all.py --config configs/config_smoke.yaml
```

This only checks that the code runs end to end; its numbers mean nothing.

## Reproducing the paper

| Paper | Command | Output |
|---|---|---|
| Table II (known attacks) | `python run_all.py --config configs/config.yaml` | `results/main/tables/table_known.md` |
| Table III (zero-day) | same run | `results/main/tables/table_zeroday.md` |
| Fig. 3 | `python tools/plot_fig3.py results/main/raw` | `fig_zd_family.pdf` |
| Table IV (complementarity) | same run | `results/main/tables/table_complementarity.md` |
| Sec. V-D (response policy) | same run | `results/main/tables/table_decisions_percent.md` |
| Confidence intervals and p-values | `python tools/stats.py results/main/raw --metric zd_detection` | printed |
| Table V (reasoning agent) | see below | `results/llm_eval/` |
| Table VI (Learn phase) | `python run_all.py --config configs/config_learn.yaml --stages learn report` | `results/learn/tables/table_learn.md` |

The recorded main run took about 50 minutes for CICIDS2017 and 4 minutes for CIC-IoT-2023. To run one dataset or stage only, use for example `python run_all.py --datasets cicids2017 --stages known`.

**Model names in the result files:** `xgboost`, `lightgbm`, `random_forest`, `mlp` (classifiers); `isolation_forest`, `knn` (novelty agents); `hybrid_knn` (**proposed Hybrid-kNN**, XGBoost + kNN); `kmax_lightgbm`, `kmax_random_forest`, `kmax_mlp` (the same max-fusion with other base classifiers); `hybrid` (Hybrid-Avg baseline, XGBoost + Isolation Forest, α = 0.5). `hybrid_max` and `maxfuse_*` (max-fusion with the Isolation Forest) are intermediate variants that are not reported in the paper.

**Statistics.** `tools/stats.py` compares two models on the same splits:

```bash
python tools/stats.py results/main/raw --metric zd_detection                 # Hybrid-kNN vs XGBoost
python tools/stats.py results/main/raw --metric zd_recall
python tools/stats.py results/main/raw --metric zd_detection --b hybrid      # vs Hybrid-Avg
python tools/stats.py results/learn/raw --learn --metric zd_recall           # Learn phase, b = 400 vs 0
python tools/stats.py results/learn/raw --learn --metric zd_recall --dataset ciciot2023
```

Bootstrap intervals depend on the random resampling, so a bound can differ from the paper in the third decimal (for example, 0.004 instead of 0.005).

**Response policy.** `table_decisions_percent.md` pools all held-out flows across splits, so large families weigh more: 11.8% of zero-day flows stay Normal with Hybrid-kNN. The paper (Sec. V-D) reports the average over families, consistent with Table III: 27.7%, which is 1 − ZD Detection.

### Reasoning agent (Table V)

Each prompt design is evaluated on real alerts exported by the detection pipeline (25 per action tier and setting):

| Prompt | Export alerts | Run the LLM | Results |
|---|---|---|---|
| P1: scores only | `python run_all.py --config configs/config_alerts_p1.yaml --stages known zeroday` | `python -m llm_agent.evaluate --results results/llm_alerts_p1` | `results/llm_eval/p1_scores_only/` |
| P2: + verified facts | `python run_all.py --config configs/config_alerts_p2.yaml --stages known zeroday` | `python -m llm_agent.evaluate_v2 --results results/llm_alerts_p2 --prompt v2 --outdir results/llm_eval/p2_facts` | `results/llm_eval/p2_facts/` |
| P3: + required mitigation (final) | `python run_all.py --config configs/config_alerts_p3.yaml --stages known zeroday` | `python -m llm_agent.evaluate_v2 --results results/llm_alerts_p3 --prompt v3 --outdir results/llm_eval/p3_mitigation` | `results/llm_eval/p3_mitigation/` |

The P1 numbers in Table V come from re-scoring the P1 outputs with the same checks as P2 and P3:

```bash
python -m llm_agent.evaluate_v2 --rescore results/llm_eval/p1_scores_only/llm_outputs.jsonl --outdir results/llm_eval/p1_scores_only
```

Notes:
- P1 was run on 300 alerts from an earlier pipeline stage, before the kNN agent was added (max-fusion of XGBoost and the Isolation Forest). `configs/config_alerts_p1.yaml` reproduces that run. P2 and P3 use alerts from the final Hybrid-kNN model.
- P3 uses a fresh alert sample (`llm_alert_seed: 1`) that was not inspected during prompt design.
- `llm_outputs.jsonl` holds every prompt input and model output; `llm_eval_auto.csv` holds the per-alert checks; `llm_eval_summary.json` holds the rates in Table V. Use `--dry-run` to print the prompts without calling the model.

## Protocol details

- **Preprocessing** is fit on training data only: median imputation, sign(x)·log(1+|x|), removal of constant features, z-score. Identifier columns and the destination port (a known shortcut feature) are removed from the model features; the port is kept only as context for the reasoning agent.
- **Calibration and thresholds:** 20% of each training split is held out as validation. Its benign flows define the percentile mapping and the thresholds τm, τa, τb (0.95, 0.99, 0.999 quantiles of the fused risk). Every model is evaluated at its own thresholds, so all models run at the same benign false-positive rates.
- **Zero-day protocol:** every attack family with at least 500 flows is held out in turn. The rest is split 80/20 into training (with validation) and test. The code asserts that the held-out family never reaches training or validation. Each split is repeated with seeds 0, 1, 2.
- **Metrics:** ZD Recall is the share of held-out flows reaching Alert or Block (> τa). ZD Detection is the share reaching any non-Normal action (> τm). ZD AUC is threshold-free. See `stal/metrics.py`.
- **Learn phase:** the held-out flows and benign test flows are split into a feedback pool and a never-reviewed evaluation pool. The analyst, simulated with ground-truth labels, reviews the b highest-risk escalated flows (b ∈ {25, 100, 400}).

## Citation

```bibtex
@inproceedings{stal2027,
  author    = {Rajput, Vaishali and Pawar, Pranav M. and Mukherjee, Mithun and Muthalagu, Raja},
  title     = {A Hybrid Agentic {AI} Framework for Zero-Day Threat Detection and Explainable Response},
  booktitle = {Proc. COMSNETS 2027 Workshop on Cybersecurity and Privacy (CSP)},
  year      = {2027}
}
```

## License

Released under the MIT License (see `LICENSE`). The CICIDS2017 and CIC-IoT-2023 datasets are subject to their own terms of use from the Canadian Institute for Cybersecurity.
