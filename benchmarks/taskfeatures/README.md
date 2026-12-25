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

- The version with feedback is also a second attempt by an AI that had seen the first. A second attempt without scores was not tested, so we cannot say how
  much of the gain comes from the scores themselves.
- Most gains are small. Murmur is still the only large one.
- For survival, MiniRocket is far ahead of every feature set (66.1 against at most 58.4), so the features miss something there.
- The intervals cover other people, not other tasks, and the same AI wrote everything.

## Deviations from the second plan

- `age` has 648 people and `survival` 610, against "up to 584" and "about 900" in the plan. Only the people with a high-resolution ECG can be used for `survival`.
- `birth` has 550 people instead of 552. The other two have no window with at least half of the signal.
- An error on flat signals in `once_new.py` was corrected before `survival` was scored.
