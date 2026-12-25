# Plan: does feedback help on new tasks?

Written on 25 December 2026, before any score on these tasks. In the first test ([PLAN.md](PLAN.md)) feedback added 0.77 points, but one task out of
eight (heart murmurs) carried all of it. This test asks only whether that was a lucky case.

## Ten new tasks

All are public (PhysioNet, OpenNeuro), and this project has not used them. Several signals are less often described than an ECG.

| Task | People | Signal | Classes |
| --- | --- | --- | --- |
| age (autonomic-aging-cardiovascular) | up to 584 | ECG and continuous blood pressure at rest, 40 s | under 30 (at most 250 people), 30 to 49, 50 and over |
| birth (ctu-uhb-ctgdb) | 552 | heart rate of the unborn child and contractions, 20 min, the last three such windows | pH of the cord blood at most 7.15, or higher |
| brugada (brugada-huca) | 356 | ECG, leads V1 to V3, 12 s | Brugada syndrome, none (the 7 unclear people are left out) |
| balance (hbedb) | 163 | sway of the centre of pressure while standing, two directions, 30 s | under 60, 60 and over |
| retina (perg-ioba-dataset) | about 300 | electrical response of the retina, both eyes, 0.15 s | normal, any diagnosis |
| survival (music-sudden-cardiac-death) | about 900 | ECG of people with heart failure, three leads, 10 s | died of the heart, survived |
| tremor (ds004584) | 149 | EEG at rest, 6 electrodes, 10 s | Parkinson's, control |
| gesture (grabmyo, first session) | 43 | muscle signals, 4 electrodes on the forearm, 2 s | 6 hand gestures |
| pulse (butppg) | 50 | pulse wave from a phone or watch, 10 s | usable, not usable |
| stress (wearable-device-dataset) | about 36 | acceleration, pulse wave, skin conductance and temperature at the wrist, 1 min | stress test, cycling, sprints |

In the last three, a window has its own class, so the score is for windows. In the others it is for people. A dataset that cannot be prepared is
reported and left out. Women and births count as people in `birth`.

## What is the same as in the first test

Half of the people are test people (seed 0), in a file that only the final test opens. Same baseline, classifier, generic features, number of values
(24 per channel), rounds (the same first eight, then two rounds of eight after cross-validation on the training people), score and intervals. The features
written once are published before any score, and those written with feedback before the final test. The candidates of `../invented` are not drawn again.

## Final test, once

1. **Does feedback help?** With feedback minus written once, mean over the ten tasks. Yes if the 95% interval is above 0.
2. **Is it more than one lucky task?** The same without the task that gains most. Only if this interval is above 0 too, feedback helps in general.
3. **Can we tell beforehand when it helps?** Choose the version with feedback only if it is more than 1 point better in cross-validation on the
   training people, and the one written once otherwise. This rule was made after the first test, where it would have picked only murmurs. It works if the choice
   minus written once has an interval above 0. If no task passes, the rule is untested.

What follows: if 1 and 2 are yes, the loop belongs in the workflow. If only 3 is yes, it belongs there with that check. Otherwise we leave the loop out.

Secondary: written once minus generic, which repeats the main result of the first test, each task alone, and both tests together (18 tasks).

## Known limits

As in the first plan. One AI wrote both versions, and it has seen the results of the first test. The intervals cover other people, not other tasks.
