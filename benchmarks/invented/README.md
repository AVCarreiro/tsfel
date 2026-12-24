# Features that an AI invented

An experiment outside the library: an AI (Claude) wrote 89 candidate features, and a search kept the eight that helped.
[PLAN.md](PLAN.md) was committed before the first score, and `features.py` before the final test.

```
python benchmarks/invented/evaluate.py --output accuracy.csv                                       # about an hour
python benchmarks/invented/evaluate.py --output benchmarks/invented/final_accuracy.csv --report   # our numbers
```

## Result

Mean accuracy. "TSFEL" is raw+diff+shape after `DropCorrelated`, with extremely randomised trees.

| Datasets | TSFEL | TSFEL + invented | MiniRocket |
| --- | --- | --- | --- |
| 34 untouched ones (the final test) | 78.9% | 80.1% | 77.7% |
| 56 UCR datasets of the gate | 83.5% | 84.9% | 84.6% |
| 56 UCR datasets the features were invented on | 88.8% | 89.8% | 89.7% |

- **Primary result: success.** On the untouched datasets the gain is 1.2 points (95% interval 0.7 to 1.8), with 27 wins, 1
  tie and 6 losses, p = 0.0001. With one average per family of related datasets it is 1.0 points, p = 0.0007.
- **MiniRocket on the untouched datasets**: the new set is 2.4 points ahead (1.2 to 3.6, p = 0.001).
- **MiniRocket on all 112 UCR datasets**: 87.4% against 87.2%, which is level (p = 0.32). Before, TSFEL was behind (p = 0.004).

## Limits

- `ucr.py` scales every window before MiniRocket, which hides the level and size of the signal that TSFEL can use. After
  the final test we also ran MiniRocket on unscaled windows (`minirocket_unscaled.csv`). It gets 78.5%, and the new set is 1.6
  points ahead (0.5 to 2.7, p = 0.011). Against the better of the two on each dataset, chosen afterwards, the lead is 0.6 points and
  not significant (p = 0.20).
- Much of the gain does not depend on the exact formulas. In the search, 12 candidates picked at random gained about 0.8 points,
  and the best sets about 1.0 (small training sets).
- The gate accuracies were used to drop one formula, so the 84.9% is slightly optimistic. The 89.8% is more so.
- Only single-channel data and classification were tested.
- `final_accuracy.csv` holds the scores of the test, and its `ms_per_window` were measured while other work ran. Alone on one
  core, the invented features take 0.2 ms for a window of 500 samples, on top of 1.2 ms.

## Files

`features.py` has the eight formulas (125 values per signal), `candidates.csv` all 89 with their sentences, `gate_accuracy.csv` the
gate with each formula left out, and `ucr_accuracy.csv` the final set on the 112 UCR datasets.
