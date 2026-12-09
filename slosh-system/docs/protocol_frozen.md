# Frozen experiment protocol

**Status: NOT YET FROZEN.** Fill in every field on the warm-up recording or from theory, write the
date and time, commit this file, and only then start any evaluation run (protocol §8.2, D11). Do not
change it afterwards; if something must change, add a dated note below explaining why, and say so
in the paper.

Frozen on (date, time, timezone): ______________________  by: ______________________

| Item | Value |
|---|---|
| Task and label order | `bluesky_topic`: A News and politics, B Sports, C Technology and science, D Entertainment and culture, E Everyday life and other (R-TSK-2) |
| Labelling guidelines | `docs/labelling_guidelines.md` at commit ________ |
| Capture filters | langs [en], accept_missing_lang false, min_chars 20, min_words 3, exclude_replies false, max_chars 500 |
| keep_fraction (from `capture --probe`) | ________ |
| Warm-up recording | `bsky-warm`, started ________, duration ________, sha256 ________ |
| Evaluation recording | `bsky-eval`, started ________, duration ________, sha256 ________ |
| Excerpts (600 s, from `trace summary`) | surge=____-____ typical=____-____ quiet=____-____ |
| Stress excerpt | stress=<surge>@target:1.5 (time-compressed; reported as such) |
| Reference capacity (`slosh.calibrate`) | ________ items/s on ________ (machine) |
| policy.peak_rate_hint (live only) | ________ |
| Policies (main grid) | slosh, reference_only, static_cascade, ocl_style, load_adaptive, random_shed, proxy_only |
| Ablations | no_stratify, no_virtual_queue, fixed_eligibility, fixed_alpha, no_guard, naive_estimator on surge and stress |
| Seeds | --seeds 1 2 3 --det-seeds 1 |
| Human sample | 300 items, seed 11, from the three real excerpts |

## Notes after freezing

(none)
