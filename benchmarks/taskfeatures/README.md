# Features that an AI writes for one task

A pilot outside the library, in the spirit of DeepFeature (arXiv 2512.08379): Claude wrote 24 values per channel for each of eight tasks,
once from the description of the task alone, and once with feedback. [PLAN.md](PLAN.md) was published before the first score, `once.py` before
any score and `feedback.py` before the test people were scored.

```
python benchmarks/taskfeatures/prepare.py --data FOLDER          # downloads several GB
python benchmarks/taskfeatures/evaluate.py test --data FOLDER --search CANDIDATES --output predictions.csv
python benchmarks/taskfeatures/evaluate.py report --output predictions.csv
```

`CANDIDATES` is the folder with the search code of `../invented`, which is not in the repository.

## Result

AUROC on people that neither Claude nor the classifier had seen (50 is chance). Everything is added to TSFEL and the eight features of
`../invented`. "Generic" is catch22 with mean and standard deviation, also 24 values per channel.

| Task | Test people | TSFEL + eight | + generic | + written once | + with feedback | MiniRocket |
| --- | --- | --- | --- | --- | --- | --- |
| rhythm | 1,323 | 90.6 | 90.5 | 92.1 | 91.9 | 91.6 |
| heart | 1,454 | 87.5 | 87.5 | 89.4 | 89.3 | 84.8 |
| murmur | 436 | 74.3 | 74.0 | 77.1 | 83.9 | 76.0 |
| parkinson | 234 | 79.0 | 79.1 | 79.1 | 79.7 | 77.5 |
| voice | 103 | 62.7 | 62.0 | 64.5 | 63.0 | 54.1 |
| gait | 82 | 70.4 | 68.8 | 70.4 | 70.4 | 68.4 |
| dementia | 43 | 65.5 | 66.2 | 66.9 | 67.0 | 72.3 |
| sleep | 39 | 92.2 | 92.0 | 92.6 | 92.8 | 88.9 |
| **Mean** | | 77.8 | 77.5 | 79.0 | 79.8 | 76.7 |

- **Do the AI features help? Yes.** Written once minus generic: +1.50 points (95% interval +0.97 to +2.09). All eight differences are positive, and
  four are clearly above 0 on their own (heart, rhythm, murmur, sleep).
- **Does feedback help? Yes by the rule of the plan, but because of one task.** With feedback minus written once: +0.77 points (+0.19 to +1.33).
  Murmur gains 6.9 points. Without it the mean is -0.10 (-0.60 to +0.36), a check that was added after seeing the scores.
- **More generic features do not help**: catch22 changes the baseline by -0.26 points (-0.66 to +0.12), and values drawn from the unused candidates of
  `../invented` by -0.18.
- **Choosing between written once and generic by cross-validation does not help.** Cross-validation on the training people would have kept the features written once in six tasks. It would have rejected
  them for gait and dementia, where they turned out no worse than the generic ones.

## Why murmur gained

The first features compared the sound in the pause after the first heart sound with the loudest moment. The importances showed that the difference
between the two pauses of the heartbeat was the best clue, and that most murmurs were missed. The next rounds measured that difference in several pitch
ranges, in each part of the pause and beat by beat. Cross-validation showed the gain as well: 77.3 after round one, 82.9 after two and 85.3 after three.

## Limits

- The intervals cover other people, not other tasks. Eight tasks, one AI and one attempt per task.
- Claude knows these public datasets and the medical literature, so the features written once use known medicine. This is the point of the method,
  but the gain may be smaller for a signal that nobody has described.
- The version with feedback was written by the same Claude after the first one, and could reuse its ideas.
- Voice, gait and dementia have at most 103 test people, and their single results are unclear.
- Features see one channel, so nothing compares left with right or one electrode with another.
- MiniRocket is a reference on scaled windows with a ridge classifier, not tuned for AUROC.

## Deviations from the plan

- PTB-XL and ecg-arrhythmia had fewer usable people than the upper limits (2,909 and 2,648), and gaitpdb gave 165 people instead of 166.
- MiniRocket stopped twice for technical reasons (its number of threads, then probably memory) and was run again. No other score was computed twice.
- After the test, only formatting and an unused variable changed in the feature files.

# Second test: does feedback help on new tasks?

In the first test one task carried the gain from feedback. [PLAN_FEEDBACK.md](PLAN_FEEDBACK.md), published before any score, repeats the comparison on ten
new tasks, with the features in `once_new.py` and `feedback_new.py`. Both files were published before the test people were scored, once.

```
python benchmarks/taskfeatures/prepare_feedback.py --data FOLDER
python benchmarks/taskfeatures/evaluate.py test --data FOLDER --output predictions.csv --tasks age birth brugada balance retina survival tremor gesture pulse stress
python benchmarks/taskfeatures/evaluate.py report --output predictions.csv --passed birth brugada survival pulse
```

| Task | Test people | TSFEL + eight | + generic | + written once | + with feedback | MiniRocket |
| --- | --- | --- | --- | --- | --- | --- |
| age | 324 | 81.4 | 81.4 | 83.1 | 84.0 | 82.2 |
| birth | 275 | 69.7 | 69.5 | 69.4 | 69.6 | 58.3 |
| brugada | 177 | 84.8 | 84.4 | 86.5 | 87.7 | 86.4 |
| balance | 81 | 93.1 | 93.3 | 93.2 | 93.5 | 87.0 |
| retina | 152 | 77.2 | 77.4 | 77.0 | 77.4 | 70.7 |
| survival | 305 | 55.2 | 56.3 | 57.0 | 58.4 | 66.1 |
| tremor | 74 | 68.6 | 69.2 | 71.2 | 72.5 | 64.4 |
| gesture | 21 | 86.8 | 87.0 | 87.0 | 87.1 | 85.2 |
| pulse | 25 | 84.6 | 84.5 | 86.8 | 88.5 | 84.7 |
| stress | 18 | 86.5 | 86.4 | 86.8 | 86.2 | 79.9 |
| **Mean** | | 78.8 | 78.9 | 79.8 | 80.5 | 76.5 |

1. **Does feedback help? Yes.** With feedback minus written once: +0.68 points (95% interval +0.24 to +1.17). Nine of ten differences are positive,
   but only age and pulse are clearly above 0 on their own, and stress is clearly below (-0.60, -1.27 to -0.03).
2. **Is it more than one lucky task? Yes.** Without pulse, which gains most: +0.57 (+0.09 to +1.05).
3. **Can we tell beforehand when it helps? Yes, but the check costs part of the gain.** Cross-validation chose feedback for birth, brugada, survival and pulse.
   This choice minus written once: +0.44 (+0.08 to +0.85). It avoided the loss for stress and also missed the gains for age and tremor.

By the rule of the plan, the loop belongs in the workflow. The main result of the first test holds as well: written once minus generic is +0.88
(+0.42 to +1.37).

Over both tests (18 tasks), written once minus generic is +1.15 (+0.80 to +1.54), feedback minus written once +0.72 (+0.37 to +1.08), and without murmur
+0.36 (+0.04 to +0.70). The last number was not in the plan.

## Limits of the second test

- The version with feedback is also a second attempt by an AI that had seen the first. The third test below separates the two, and
  finds the same gain for a further attempt without scores.
- Most gains are small. Murmur is still the only large one.
- For survival, MiniRocket is far ahead of every feature set (66.1 against at most 58.4), so the features miss something there.
- The intervals cover other people, not other tasks, and the same AI wrote everything.

## Deviations from the second plan

- `age` has 648 people and `survival` 610, against "up to 584" and "about 900" in the plan. Only the people with a high-resolution ECG can be used for `survival`.
- `birth` has 550 people instead of 552. The other two have no window with at least half of the signal.
- An error on flat signals in `once_new.py` was corrected before `survival` was scored.

# Third test: is it really the feedback?

[PLAN_SECOND_TRY.md](PLAN_SECOND_TRY.md) compares two more rounds with scores against two more rounds without any result, on all 18 tasks. Each of the 90 rounds
was written by a new Claude that saw one text file and was not told that there were two versions. The code is in `second_try/`. It was published before the test
people were scored, once.

```
python benchmarks/taskfeatures/second_try.py test --data FOLDER --work FOLDER --output predictions.csv
python benchmarks/taskfeatures/second_try.py report --output predictions.csv
```

| Task | TSFEL + eight | First round | Second try, no scores | With scores | Scores minus second try |
| --- | --- | --- | --- | --- | --- |
| rhythm | 90.6 | 92.2 | 92.3 | 91.9 | -0.38 (-0.67 to -0.09) |
| heart | 87.5 | 88.5 | 89.7 | 89.8 | +0.11 (-0.12 to +0.34) |
| murmur | 74.3 | 78.1 | 85.7 | 85.6 | -0.12 (-2.39 to +2.00) |
| parkinson | 79.0 | 79.4 | 80.2 | 80.2 | +0.01 (-0.90 to +0.92) |
| voice | 62.7 | 63.0 | 65.2 | 66.6 | +1.45 (-0.69 to +4.05) |
| gait | 70.4 | 69.7 | 69.7 | 71.6 | +1.87 (+0.06 to +3.99) |
| dementia | 65.5 | 65.6 | 66.2 | 66.5 | +0.31 (-1.33 to +2.28) |
| sleep | 92.2 | 92.4 | 92.8 | 92.6 | -0.24 (-0.40 to -0.09) |
| age | 81.4 | 82.2 | 83.3 | 83.1 | -0.21 (-0.63 to +0.27) |
| birth | 69.7 | 69.6 | 70.2 | 68.4 | -1.79 (-3.52 to -0.32) |
| brugada | 84.8 | 85.5 | 86.8 | 87.0 | +0.15 (-1.39 to +1.53) |
| balance | 93.1 | 93.5 | 93.6 | 93.9 | +0.28 (-0.64 to +1.22) |
| retina | 77.2 | 77.2 | 77.3 | 77.0 | -0.36 (-1.39 to +0.64) |
| survival | 55.2 | 56.4 | 57.7 | 58.9 | +1.18 (-0.44 to +2.86) |
| tremor | 68.6 | 68.8 | 70.1 | 69.7 | -0.38 (-2.00 to +1.08) |
| gesture | 86.8 | 86.9 | 87.1 | 87.3 | +0.13 (-0.18 to +0.43) |
| pulse | 84.6 | 86.5 | 88.1 | 88.2 | +0.06 (-1.04 to +1.00) |
| stress | 86.5 | 86.4 | 86.7 | 86.6 | -0.12 (-0.51 to +0.26) |
| **Mean** | 78.3 | 79.0 | 80.2 | 80.3 | **+0.11 (-0.19 to +0.41)** |

1. **Do the scores matter? Not that we can see.** Both versions gain about the same over the first round: +1.27 with scores (+0.91 to +1.63) and +1.17
   without (+0.83 to +1.51).
2. **How much could we have missed?** About 0.4 points, below the 0.5 that the plan calls too small to justify the loop.

By the rule of the plan, the designer should ask for a critical second look by default, without sending scores. This changes how we read the first two tests:
the gain there was probably due to the further attempt, not to the feedback. Both versions of this test are above the baseline, by +1.83 without scores
(+1.36 to +2.33) and +1.94 with them (+1.45 to +2.44).

## Limits of the third test

- The further rounds also add features, 24 instead of 8. This test does not separate more features from better ones.
- Murmur again gains most, +7.6 without scores. Without murmur, the second try gains 0.8 on average over the first round.
- For rhythm, sleep and birth the version with scores is worse, and for gait it is better. That is more than the one result in 18 that chance alone would give, but
  the intervals do not cover the difference between two attempts by the same AI.
- Feedback here means scores, confused classes and the use of each value. Showing signals is the subject of the fourth test.
- The test people were already scored in the earlier tests, for other features. The writers may know the public datasets.
- Each writer made two tool calls, enough to read its text and save its answer, so none ran code or searched for more.

There were no deviations from the plan. All code was accepted at the first attempt, so no repairs were needed.

# Fourth test: does it help to show the signals?

[PLAN_SIGNALS.md](PLAN_SIGNALS.md) compares the second try of the third test, which saw no signals, with a version that saw three training windows of each class
before every round, as a picture and in part as numbers. This version ran through `FeatureDesigner.fit` of `prototypes/designer`, with a new Claude for each call to the
model. Its code is in `with_signals/`. It was published before the test people were scored, once.

```
python benchmarks/taskfeatures/with_signals.py test --data FOLDER --work FOLDER --output predictions.csv
python benchmarks/taskfeatures/with_signals.py report --output predictions.csv --earlier PREDICTIONS_OF_THE_THIRD_TEST
```

| Task | TSFEL + eight | No signals | With signals | With signals minus no signals |
| --- | --- | --- | --- | --- |
| rhythm | 90.6 | 92.3 | 92.3 | +0.09 (-0.19 to +0.38) |
| heart | 87.5 | 89.7 | 89.7 | -0.04 (-0.29 to +0.21) |
| murmur | 74.3 | 85.7 | 83.7 | -1.99 (-4.52 to +0.40) |
| parkinson | 79.0 | 80.2 | 79.4 | -0.80 (-1.79 to +0.20) |
| voice | 62.7 | 65.2 | 65.0 | -0.19 (-2.00 to +1.62) |
| gait | 70.4 | 69.7 | 72.0 | +2.29 (-0.54 to +5.62) |
| dementia | 65.5 | 66.2 | 66.3 | +0.13 (-1.55 to +2.01) |
| sleep | 92.2 | 92.8 | 92.9 | +0.09 (-0.06 to +0.25) |
| age | 81.4 | 83.3 | 82.5 | -0.79 (-1.37 to -0.20) |
| birth | 69.7 | 70.2 | 69.4 | -0.78 (-2.51 to +0.89) |
| brugada | 84.8 | 86.8 | 87.1 | +0.22 (-1.17 to +1.67) |
| balance | 93.1 | 93.6 | 93.3 | -0.37 (-1.35 to +0.31) |
| retina | 77.2 | 77.3 | 76.8 | -0.49 (-1.49 to +0.49) |
| survival | 55.2 | 57.7 | 58.4 | +0.71 (-0.90 to +2.40) |
| tremor | 68.6 | 70.1 | 70.0 | -0.08 (-1.42 to +1.33) |
| gesture | 86.8 | 87.1 | 86.9 | -0.22 (-0.52 to +0.08) |
| pulse | 84.6 | 88.1 | 87.7 | -0.39 (-1.26 to +0.47) |
| stress | 86.5 | 86.7 | 86.5 | -0.19 (-0.72 to +0.36) |
| **Mean** | 78.3 | 80.2 | 80.0 | **-0.16 (-0.50 to +0.18)** |

1. **Do signals help? No.** Drawing tasks again instead of people gives -0.52 to +0.23, so neither interval is above or below 0.
2. **How much could we have missed?** About 0.2 points. By the rule of the plan, signals are not worth sending for data like these.
3. **Does the prototype work from start to end? Yes.** All 18 runs finished their three rounds, with 55 calls to the model and one repair (a NumPy function that the
   check does not allow). No error in the prototype was found.

The versions with scores (80.3), with signals (80.0) and with neither (80.2) are all about 1.7 to 1.9 points above the baseline. In our tests, what the AI sees
hardly matters.

## Limits of the fourth test

- **The AI may know these public datasets and the literature about them.** Signals may matter more for unusual or private data, which this test cannot show.
- The two versions were not made side by side, and there was one attempt for each task.
- The AI saw only a few windows, chosen at random. Signals together with feedback (`share="signals", feedback=True`) were not tested.
- One writer ran a small text command to correct its own answer file, although it was told not to run any. It did not run the features.
- The test people were already scored in the earlier tests, for other features.
- Inside `fit`, 17 of the 18 runs used a smaller baseline and forest to save time, as planned. The AI did not see their results.
