# Plan: features that an AI writes for one task

Written on 25 December 2026, before any score. André approved the pilot. This is an experiment and changes nothing in the library.

**Question.** DeepFeature (arXiv 2512.08379) lets an AI write features for each task and improve them with feedback. Does
that add anything to TSFEL on people the AI has not seen, and does the feedback matter?

## Datasets

Eight tasks on recordings of people that this project has not scored. All are public (PhysioNet, OpenNeuro).

| Task | People | Signal | Classes |
| --- | --- | --- | --- |
| rhythm (ecg-arrhythmia) | up to 2,800 | ECG, leads II and V1, 10 s | sinus rhythm, sinus tachycardia, atrial fibrillation, atrial flutter |
| heart (ptb-xl) | up to 3,000 | ECG, leads I, II, V2 and V5, 10 s | normal, infarction, ST/T change, conduction disturbance, hypertrophy |
| murmur (circor-heart-sound) | 874 | heart sounds, 3 s | murmur, no murmur |
| parkinson (parkinsons-disease-smartwatch) | 469 | size of acceleration and rotation, both wrists, 10 s | Parkinson's, other movement disorder, healthy |
| voice (voiced) | 208 | a held vowel, 0.5 s | healthy, voice disorder |
| gait (gaitpdb) | 166 | force under each foot, 10 s | Parkinson's, control |
| dementia (ds004504) | 88 | EEG at rest, 6 electrodes, 10 s | Alzheimer's, frontotemporal dementia, control |
| sleep (sleep-edfx, first night in the cassette study) | 78 | 2 EEG and 1 EOG channel, 30 s | wake, N1, N2, N3, REM |

Numbers are of people before any unusable file is dropped. A dataset that cannot be prepared is reported and left out.
Half of the people of each task, drawn at random within the classes (seed 0), are the **test people**. Their windows go to a separate
file that only the final test opens.

## What is compared

Everything is added to the same baseline: TSFEL raw+diff+shape and the eight features of `../invented`, for each channel.
Then `DropCorrelated` and 300 extremely randomised trees, five seeds. Each addition is **24 values per channel**.

- **Generic**: catch22 with mean and standard deviation, which is 24 values. It was not made for any of these tasks.
- **Written once**: 24 values that Claude writes for the task from its description, without seeing any score, label or plot of the data.
  The first eight are the ones it trusts most.
- **With feedback**: the same first eight, then two more rounds of eight. Before each round Claude sees results from
  five-fold cross-validation over the *training* people: the AUROC, the confusion matrix, and how much the forest uses each new feature. A round
  may also replace earlier features, but only 24 values are kept, and 24 are written in all, not counting repairs of code that fails.

Each AI feature is a function of one channel and the sampling frequency, as in a TSFEL personal features file, with one sentence
that explains it. So none can compare channels.

Extra references: the baseline alone, 24 values drawn from the unused candidates of `../invented` (five draws), and MiniRocket.

## Final test, once, after the feature code is pushed

Score: AUROC, averaged over the classes (each against the rest). A person's windows are averaged into one prediction, except for
sleep, where each window has its own class. Intervals come from drawing the test people again with replacement within each task,
2,000 times, and averaging over the tasks. They cover other people, not other tasks.

1. **Do the AI features help?** Written once minus generic, mean over the tasks. Yes if the 95% interval is above 0.
2. **Does feedback help?** With feedback minus written once. If the interval is not above 0, we drop the loop.

Secondary: each against the baseline, each task alone, and whether a simple gate works (keep the AI features only if they beat the
generic ones in cross-validation on the training people). A result of no gain is a valid result and will be reported as such.

## Known limits

- One AI, one attempt per task. Claude knows these public datasets and the literature on them, so "unseen" is about the people.
- Claude writes both AI sets in one session. The second one can reuse ideas from the first.
- Eight tasks are few, and dementia, gait and voice have under 110 test people each.
