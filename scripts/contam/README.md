# RuBQReranking contamination check (results#870)

Question: do the RuBQReranking queries that [adamo1139/exploratory_contamination_check](https://github.com/adamo1139/exploratory_contamination_check) flags as overlapping with Chopper's training data (`docs/rubq/matches.csv`: 139 queries, 89 of them "equivalent") score better than the rest?

- `rubq_preds.py <out dir>`: runs the released `wiiiktor/chopper-0.31B` on RuBQReranking with mteb and saves the per-query passage scores (`chopper_models.py` is the MTEB wrapper).
- `rubq_contam_check.py <matches.csv> <predictions.json>`: per-query MAP@1000 and MRR, flagged vs. rest, plus 5,000 random query sets of the same size.
- `RuBQReranking_predictions.json.gz`: the per-query predictions from that run (1,551 queries).

Result (main score MAP@1000):

| set | n | MAP | rest | random sets, median | p (random >= flagged) |
|---|---:|---:|---:|---:|---:|
| all queries | 1,551 | 0.8156 | | | |
| flagged | 139 | 0.8110 | 0.8161 | 0.8161 | 0.59 |
| equivalent only | 89 | 0.8312 | 0.8147 | 0.8162 | 0.29 |

The re-run gives 0.8156; the submitted result file has 0.8168 (newer wrapper version).
