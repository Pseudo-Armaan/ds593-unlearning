# DS 593: Machine Unlearning with SISA

Armaan Suden, Eric Tian, Hiya Verma. DS 593 Privacy-Conscious Computer Systems, Fall 2026.

We implement SISA (Sharded, Isolated, Sliced, Aggregated) training for an income-prediction
model on the UCI Adult dataset, so that a person's data can be deleted by retraining only
the shard that held it. We extend SISA to **user-level sharding**, where all of a user's records
(across up to three simulated services, `source1`-`source3`) live in one shard, so a user can delete
all of their data or only one source by retraining a single shard. We compare SISA to full
retraining (exact, slow) and fine-tuning (approximate, fast) on deletion speed, accuracy, and
whether deleted data is actually forgotten, using a shadow-model membership-inference attack and
a canary audit.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The dataset downloads automatically from OpenML the first time you run any script.

## Run

```bash
# sanity checks
python test_sisa.py                       # SISA
python test_sliced.py                     # sliced SISA
python test_users.py                      # user-level sharding and per-source deletion

# experiments (each saves CSVs to results/)
python experiments.py                     # speed, accuracy, MIA (logistic regression), equivalence check
python sliced_sisa.py                     # slicing: retraining time for 1, 4 and 8 slices
python partial_deletion_experiments.py    # whole-user vs one-source deletion
python mia_mlp.py                         # MIA against an MLP that memorizes (10-20 min)
python canary_audit.py                    # canary audit (5-10 min)
python mia_overfit.py                     # MIA against a fully overfit MLP (about 7 min)
python mia_overfit.py --dedup             # same, with exact duplicate records removed

# figures (saved to figures/)
python plots.py                           # figs 1, 2, 3 and 7 from the CSVs

# live demo
python demo.py
```

Every experiment script accepts `--quick` for a small run that just checks everything works.
Run `partial_deletion_experiments.py` before `plots.py` so that Figure 7 can be drawn.

## Files

| File | What it does |
|---|---|
| `data.py` | Loads UCI Adult, drops missing rows, one-hot encodes and scales features, 80/20 split |
| `baseline.py` | `FullRetrain` (retrain from scratch on each deletion), `FineTune` (approximate unlearning), `evaluate` |
| `sisa.py` | `SISA`: random, stratified or feature-based sharding; majority vote or probability averaging; deletion retrains only affected shards; user-level sharding via `fit(..., user_ids, sources)` and `delete_users(users, source=None)` |
| `sliced_sisa.py` | `SlicedSISA`: each shard trained slice by slice with checkpoints; a deletion resumes from the checkpoint before the affected slice |
| `users.py` | Simulates users with 1-3 records (one per source): lookalike users (similar profiles) or random users (control) |
| `mia.py` | Shadow-model membership-inference attack (Shokri et al.) |
| `experiments.py` | Deletion speed, accuracy, MIA on logistic regression, and the equivalence check |
| `partial_deletion_experiments.py` | Record-level vs user-level sharding for whole-user and one-source deletion requests |
| `mia_mlp.py` | Membership-inference attack against an unregularized MLP (256x256) |
| `canary_audit.py` | Canary audit: (A) does each method erase inserted canaries? (B) does deleting one source forget the person? |
| `plots.py` | Makes the figures for the paper and slides |
| `demo.py` | Interactive terminal demo: add users, query the model, delete a user and show it was forgotten |
| `test_*.py` | Sanity checks for SISA, sliced SISA and user-level deletion |

## Experiments

1. **Deletion speed**: time per deletion for 1, 5, 10, 20, 50 shards vs full retraining and fine-tuning (5 seeds, 100 deletions each).
2. **Accuracy**: accuracy and recall on the >50K (minority) class after deletions, random vs stratified sharding.
3. **Equivalence check**: SISA's retrained shard model is identical to a fresh model trained on that shard without the deleted record.
4. **Slicing**: retraining time per deletion with 1, 4 and 8 slices (5 shards).
5. **User-level deletion**: shards retrained and speed-up for whole-user and one-source requests, record-level vs user-level sharding.
6. **Membership inference**: shadow-model attack AUC on deleted records before vs after deletion, for logistic regression and an MLP (0.5 = attacker cannot tell them apart from never-seen records).
7. **Canary audit**: attack AUC on inserted canaries (records with flipped labels) before and after deletion for full retraining, SISA and fine-tuning; and per-source deletion for canary users whose other records are lookalikes or unrelated.
8. **Fully overfit MLP**: shadow-model attack AUC before and after deletion for an MLP that fits its 2,000 training records (99.8% training accuracy), for full retraining, SISA and fine-tuning for 5, 20 and 50 epochs, with and without exact duplicate records (5 seeds).

## Outputs

| Results (`results/`) | Figures (`figures/`) |
|---|---|
| `speed_accuracy.csv`, `summary.csv` | `fig1_delete_time`, `fig2_accuracy` |
| `mia.csv` | `fig3_mia` |
| `equivalence.csv` | |
| `mia_mlp.csv` | `fig4_mia_mlp` |
| `user_deletion.csv`, `user_summary.csv` | `fig7_user_deletion` |
| `source_privacy.csv` | `fig5_source_privacy` |
| `canary_methods.csv`, `canary_users.csv` | `fig6_canary_audit` |
| `mia_overfit.csv`, `mia_overfit_dedup.csv` | `fig8_mia_overfit`, `fig8b_mia_overfit_dedup` |

Figures are saved as both `.png` and `.pdf`.

## AI Use Disclosure

AI tools were used during this project as follows:

- **Debugging:** Claude (Anthropic) was used for debugging throughout the project.
- **Code structure:** the skeleton and structure of certain files were generated using Claude, then filled in, modified and tested by the team.
- **Autocomplete:** Visual Studio IntelliCode was used to autocomplete large chunks of similar or repetitive code.

All code was reviewed, run and tested by the team, and all experimental results come from running the code in this repository.
