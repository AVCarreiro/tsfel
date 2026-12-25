# Plan: is it really the feedback?

Written on 25 December 2026, before any feature or score of this test. In the first two tests feedback added 0.72 points of AUROC over 18 tasks (0.37 to 1.08).
But the version with feedback was also a second attempt. This test separates the two.

## Three steps for each task

Every step is written by a separate Claude that starts without memory of this project. It gets one text file and returns code. The text is the prompt of
`prototypes/designer` with `share="scores"`, so no signals are shown and no dataset is named.

1. **First round:** eight values, shared by both versions.
2. **With scores:** two more rounds of eight. The text has the code so far, the score, the confused classes and how much each value is used, all from
   cross-validation on the training people.
3. **Second try:** two more rounds of eight. The text has the code so far and asks for a critical second look, but gives no result of any kind.

Both versions end with 24 values per channel. The files have random numbers as names, and the writers are not told that there are two versions. Code that fails goes
back with its error message in both versions, at most three times. After that, the round adds nothing.

## Data and scoring

The 18 tasks of [PLAN.md](PLAN.md) and [PLAN_FEEDBACK.md](PLAN_FEEDBACK.md), with the same training and test people, baseline, classifier, score and intervals. All
code is pushed before the test people are scored, once.

## Questions

1. **Do the scores matter?** With scores minus second try, mean over the tasks. Yes if the 95% interval is above 0.
2. **If not, how much could we have missed?** The upper end of that interval. Below 0.5 points, we call any effect too small to justify the loop.

What follows: if 1 is yes, the loop stays as it is. If 1 is no and the upper end is below 0.5, the designer should ask for a second look by default, which is simpler and sends
less. Otherwise the test cannot tell, and we say so.

Secondary: each version minus the baseline, each version minus the first round alone, and each task alone.

## Known limits

- The test people were scored in the earlier tests. Their results were not used to choose tasks or prompts here, and the writers do not see them, but they are not fresh.
- The writers may know the public datasets and the literature.
- The writers are Claude helpers in a coding tool, not plain calls to a model. They are told to use only their file, which we cannot fully check.
- One attempt per task. The intervals cover other people, not other tasks or other attempts.
