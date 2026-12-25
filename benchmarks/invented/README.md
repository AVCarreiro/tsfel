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
- Only classification was tested. This final test has single-channel data only; for more channels see below.
- `final_accuracy.csv` holds the scores of the test, and its `ms_per_window` were measured while other work ran. Alone on one
  core, the invented features take 0.2 ms for a window of 500 samples, on top of 1.2 ms.

## Files

`features.py` has the eight formulas (125 values per signal), `candidates.csv` all 89 with their sentences, `gate_accuracy.csv` the
gate with each formula left out, and `ucr_accuracy.csv` the final set on the 112 UCR datasets.

## Multichannel data

[PLAN_MULTICHANNEL.md](PLAN_MULTICHANNEL.md) was committed before any score. The same eight features are computed for each channel alone.

```
python benchmarks/invented/multichannel.py --output benchmarks/invented/multichannel_accuracy.csv --report   # our numbers
```

| Datasets | TSFEL | TSFEL + invented | MiniRocket |
| --- | --- | --- | --- |
| 35 untouched ones, the core of the Multiverse collection | 74.8% | 76.0% | 76.3% (77.0% on unscaled windows) |
| 23 UEA datasets, used before in this project | 71.5% | 72.6% | 72.5% |
| 4 activity datasets, used before in this project | 82.1% | 82.6% | 75.7% |

- **The gain holds**: 1.3 points on the untouched datasets (95% interval 0.3 to 2.4), with 21 wins, 3 ties and 11 losses,
  p = 0.023. With one average per family it is 1.2 points, p = 0.049. This is weaker evidence than on single-channel data.
- It is uneven. CounterMovementJump alone gains 13.7 points. The untouched datasets have only one split each, and some
  of the test sets are very small (7 windows in KIMORE-PR-C).
- **MiniRocket**: no clear difference in either direction on the untouched datasets (p = 0.33, and 0.83 on unscaled windows).
- The plan expected 35 datasets, and all 35 ran. The four activity datasets are also in the collection's core and were left out as already used.
- `multichannel_used_accuracy.csv` has the scores of the new set on the data used before. The other columns of that part of the table
  are in `uea_results.csv` and `har_results.csv`.

## Features that compare channels

[PLAN_CHANNELS.md](PLAN_CHANNELS.md) was committed before any of these features was computed, and `channels.py` and `channel_test.py`
before the final test. Six ideas for how channels move together: shared moves, passing it on, who goes first, one shared motion,
restless together, and together then apart. They give 56 values for a signal, plus three for each channel.

```
python benchmarks/invented/channel_test.py --output benchmarks/invented/channel_accuracy.csv --report   # our numbers
```

| Untouched datasets | TSFEL + eight | with the six | with plain correlation | MiniRocket |
| --- | --- | --- | --- | --- |
| Main set, 23 | 63.2% | 62.9% | 63.1% | 61.8% (62.3% on unscaled windows) |
| Related set, 32 | 74.1% | 74.3% | 73.8% | 76.4% (79.2% on unscaled windows) |

- **No gain on the main set**: -0.2 points (95% interval -0.6 to 0.1), with 6 wins, 2 ties and 15 losses, p = 0.11. The interval
  leaves little room for a useful gain on data like this.
- **Nor elsewhere**: +0.2 points on the related set (p = 0.47) and 0.0 on all 55 (p = 0.67).
- **No clear difference from plain correlation**, which also adds nothing: -0.2 points on the main set (p = 0.78).
- The six gained 0.6 points on the development datasets, where the way of adding them was chosen. That gain did not carry over.
- About half of the main set are brain recordings, and most of those score low with every method, so it says little about motion
  capture or industrial sensors. The related set has more body movement, but 18 of its 32 datasets are ties, because the test sets are small
  (28 of them have 60 windows or fewer).
- **MiniRocket**: no clear difference on the main set (p = 0.43, and 0.85 on unscaled windows) or on the related set (p = 0.43, and 0.11
  on unscaled windows, where it is 4.9 points ahead on average).
- All 55 datasets ran. Nine datasets over 5 GB were left out beforehand, as the plan says.
