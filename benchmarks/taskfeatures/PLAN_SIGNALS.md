# Plan: does it help to show the signals?

Written on 25 December 2026, before any feature or score of this test. Users of the designer in `prototypes/designer` must choose what the AI may see:
`share="signals"` or `share="scores"`. In [the last test](PLAN_SECOND_TRY.md) the AI saw no signals. Here it sees some.

## Two versions

1. **No signals:** the version "second try, no scores" of the last test. Its features and predictions exist already and are not made again.
2. **Signals:** `FeatureDesigner.fit` with `share="signals"` and otherwise the default settings: three rounds of at most eight values, no scores, the Docker sandbox and at
   most ten calls. Before each round the AI gets three training windows of each class as a picture, and one of them also as numbers.

The model behind `fit` is a separate Claude for each call, without memory of this project. It gets the whole conversation so far as a text file, with the pictures, as a
model behind a key would. Files have random numbers as names. Code that fails goes back through the repair of `fit`. If a run ends early, the finished rounds
count.

One task, `brugada`, is a rehearsal of the whole chain. If the prototype has an error there, it is corrected and the rehearsal is repeated. If the rehearsal
works, its features count for the test. The other tasks use a smaller baseline and a smaller forest inside `fit`, to save time. The AI does not see any result of
them, so this cannot change its features.

## Data and scoring

The 18 tasks, training and test people, baseline, classifier, score and intervals of the last test. All code is pushed before the test people are scored, once.

## Questions

1. **Do signals help?** Signals minus no signals, mean over the tasks. There are two 95% intervals: one from drawing people again, and one from drawing tasks
   again, which also covers luck in a single attempt. Yes if both are above 0, and they hurt if both are below 0.
2. **If neither, how much could we have missed?** The upper end of the wider interval. Below 0.5 points, we call signals not worth sending for signals like these.
3. **Does the prototype work from start to end** with answers that were not prepared? We report every error, repair and early end.

`share` stays a choice of the user whatever the result. The result only changes the advice in the README.

Secondary: each task alone, and signals minus the baseline.

## Known limits

- The versions were not made side by side. The text is almost the same, but the version without signals got its earlier code in a single text, not as a conversation.
- The AI may know the public datasets and the literature. Signals may matter more for data that it cannot know, which only a private dataset can show.
- The test people were scored in the earlier tests, for other features.
- The writers are Claude helpers in a coding tool, not plain calls to a model. They are told to use only their files.
- One attempt per task.
