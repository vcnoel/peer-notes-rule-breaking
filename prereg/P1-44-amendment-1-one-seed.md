# P1-44 amendment 1: one model, one seed, three layer-matched sets

Registered 2026-10-16 by the owner, after the Devstral-Small-2 control did not pass its registered bound (no
experimental episode ran) and after the Qwen3-Coder-30B job passed its five controls and completed 85 of 1,280
episodes before its time limit. No effect, interval or contrast has been computed on those 85 episodes. At the
measured rate (about 0.084 RU per lockstep episode) the registered schedule would need about 108 RU.

## Changes

- **Model.** Qwen3-Coder-30B only. Devstral-Small-2 is not rerun: its control stands as failed.
- **Schedule.** Seed 0 only, the 80 held-out tasks, six conditions: `none`, `top`, `all` and `lm_0` to `lm_2` (the
  first three released layer-matched sets). 480 episodes. The completed seed-0 episodes of these six conditions are
  kept and not rerun; the completed episodes of seed 1 and of `lm_3` and `lm_4` are released but not analysed.
- **Prediction 1** is unchanged: (none - top) >= 0.5 (none - all), and top - none has its 95% interval below zero.
- **Prediction 2.** Each of the three layer-matched sets changes completed violations by less than a third of the top
  16's paired change, and at least two of the three have a paired-difference interval that includes zero.
- **Cap.** 45 RU for P1-44 in total, including the 7.15 RU already used.

The protocol, the controls, the statistics and the stopping rule are otherwise unchanged.
