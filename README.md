# DS 593: Machine Unlearning with SISA

Armaan Suden, Eric Tian, Hiya Verma. DS 593 Privacy-Conscious Computer Systems, Fall 2026.

We implement SISA (Sharded, Isolated, Sliced, Aggregated) training for an income-prediction
model on the UCI Adult dataset, so that a person's record can be deleted by retraining only
the shard that held it. We compare it to full retraining (exact, slow) and fine-tuning
(approximate, fast) on deletion speed, accuracy, and whether deleted records are actually forgotten.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The dataset downloads automatically from OpenML the first time you run any script.

## Run

```bash
python test_sisa.py         # sanity checks for SISA
python test_sliced.py       # sanity checks for sliced SISA
python experiments.py       # all experiments, saves CSVs to results/ (a few minutes)
python plots.py             # figures from the CSVs, saved to figures/
```

Use `python experiments.py --quick` for a small run that just checks everything works.

## Files

| File | What it does |
|---|---|
| `data.py` | Loads UCI Adult, drops missing rows, one-hot encodes and scales features, 80/20 split |
| `baseline.py` | `FullRetrain` (retrain from scratch on each deletion), `FineTune` (approximate unlearning), `evaluate` |
| `sisa.py` | `SISA`: random, stratified or feature-based sharding; majority vote or probability averaging; delete retrains only affected shards |
| `sliced_sisa.py` | `SlicedSISA`: each shard trained slice by slice with checkpoints; a deletion resumes from the checkpoint before the affected slice |
| `mia.py` | Shadow-model membership-inference attack (Shokri et al.) |
| `experiments.py` | Runs Experiments 1-3 and the equivalence check |
| `plots.py` | Makes the figures for the paper and slides |

## Experiments

1. **Deletion speed**: time per deletion for 1, 5, 10, 20, 50 shards vs full retraining and fine-tuning (5 seeds, 100 deletions each).
2. **Accuracy**: accuracy, F1 and recall on the >50K (minority) class after deletions, random vs stratified sharding.
3. **Forgetting**: membership-inference attack AUC on 500 deleted records before vs after deletion (0.5 = attacker cannot tell them apart from never-seen records).
4. **Equivalence check**: SISA's retrained shard model is identical to a fresh model trained on that shard without the deleted record.

Results: `results/summary.csv`, `results/mia.csv`, `results/equivalence.csv`. Figures: `figures/`.
