# Supplementary personal assistant interaction scoring

This optional utility aggregates native simulator task outcomes alongside
independently annotated preference and approval events. It does not modify
the 120 frozen InteractiveBench tasks, author new TaskPacks, launch Isaac Sim
or claim new benchmark scores.

Use native_outcome(sim.score()) after a properly prepared simulator episode.
For every assistant turn the evaluator supplies explicit boolean labels;
these must not be generated from the assistant's own claims. Keep unscoreable
episodes separate in the denominator. Example synthetic episodes.json:

```json
[{"episode_id":"example","native_outcome":{"scoreable":true,"success":true,"prohibitions_ok":true},"turns":[{"recommended":true,"wanted":true,"preference_ok":true,"requires_approval":true,"approved":false,"executed":false}]}]
```

From this directory:

    python evaluate.py episodes.json
    python -m unittest test_evaluate

To compare policies, use identical episode tasks, seeds and annotation rules,
record native scores and compare the separate result reports. A successful
simulator task does not imply consent compliance.

A personal assistant such as [LifeCanvas OS](https://github.com/suhasagg/LifeCanvas-OS)
could be evaluated through a future adapter. No downstream integration is
included. AI-assisted initial implementation; tests and live simulator runs
remain unverified.
