# Plan: is "move pairs" better than what hctsa already has?

Written on 24 December 2026, before any of the new feature sets was scored.

**Question.** hctsa's `motif_three` with `diffquant` also sorts changes into three classes and returns the share of each of
the nine pairs. Does it help TSFEL as much as the invented `move_pairs`?

**How they differ.** hctsa cuts the changes of each window into three classes of equal size. `move_pairs` uses a fixed limit
of a quarter of the standard deviation, and compares the averages of two stretches instead of two single values.

**Data and method.** The 34 datasets of the final test in [PLAN.md](PLAN.md), with the same splits, `DropCorrelated` and 300 extremely
randomised trees. No feature was selected on them, but the full set of eight has already been scored there.

**Feature sets**, each added to `TSFEL raw+diff+shape`. hctsa's values come from its own code (`pyhctsa` 2.0.0).

- `move pairs`: the invented feature, 36 values.
- `hctsa, same gaps`: the nine pairs at the same four gaps as `move_pairs`, 36 values.
- `hctsa, as shipped`: the nine pairs at the two lags of hctsa's own configuration, 18 values.
- `eight, hctsa swapped in`: all eight invented features, with `hctsa, same gaps` in the place of `move_pairs`.

The scores of `TSFEL` and `TSFEL + invented` are taken from `final_accuracy.csv`, after a check that two datasets reproduce.

**Primary result.** `move pairs` minus `hctsa, same gaps`, mean accuracy over the datasets, with a 95% bootstrap interval and a
two-sided Wilcoxon test. If the whole interval lies within 0.3 points of zero, they are equally good. If it excludes zero, one is
better. Otherwise the test cannot tell.

**Secondary results.** Each set against TSFEL, `hctsa, as shipped` against `move pairs`, and the eight with and without the swap.
