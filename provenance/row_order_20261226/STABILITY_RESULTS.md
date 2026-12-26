# When an edited answer moves with the report

[Study 35](RESULTS.md) · [Retrospective questions](STABILITY.md) · [Per-pair choices](stability.csv) · [Recount](stability.py)

**The hardest address provided a particularly clean failure.** In 252
Reset pairs the edited address was ON/OFF, all four reports were
correct and all other rows were preserved. In every pair there was
at least one instance in which the destination changed to follow
the visible table. In 14 pairs this happened all eight times.

For each choice hold the person, internal edit and A/B order fixed.
Show the original report and the complementary one. Every row of
the visible table switches actions. Three rows should follow it.
The edited row should retain the person's default. No reading here
identifies which of the four visible rows, if any, caused the change.

## What moved?

Among all 1,152 Reset pairs, 966 got all 48 protected choices right.
All 966 had exact reports. The other 186 include 16 with correct
destinations and 170 with misses on both parts. In the 966 the
[breakdown](stability_motion.json) is as follows.

| Destination | Pairs | All 8 right with original display | All 8 right with complement | All 16 right | Followed visible action at least once | Followed all 8 times |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OFF/OFF | 260 | 85 | 55 | 37 | 218 | 10 |
| OFF/ON | 263 | 176 | 68 | 53 | 160 | 1 |
| ON/OFF | 252 | 42 | 0 | 0 | 252 | 14 |
| ON/ON | 191 | 72 | 13 | 8 | 180 | 11 |
| All | 966 | 375 | 136 | 98 | 810 | 36 |

Of the 868 failures in this subset, 599 had just one type of
failed comparison. The answer matched the visible destination in
both displays and thus changed when the report changed. This happened
in 216 of the 252 ON/OFF pairs. Other outcomes matter at OFF/ON.
There, in 294 of 2,104 comparisons the chosen action was *opposite*
to the visible action in both displays.

Across the 966 × 8 comparisons, 3,675 stayed correct, 67 stayed
wrong, 3,536 followed the visible destination, 365 opposed it and
85 had at least one tie. These mutually exclusive outcomes compare
two answers each. The two changing patterns are descriptions of
chosen names. Neither establishes a copying mechanism.

## How much can a comparison of answers catch?

Return to **all** 1,152 pairs including writing and protection
failures. Convert A and B back to names. Require the answer to stay
fixed across reports. The stronger check also requires one name per
person across the included option orders and origins, with opposite
choices when both people are present. A tie always fails. Neither
check sees the gold name. Scoring a check against the answers it
inspects is diagnostic. A correct set must pass by construction.

| Reset unit | Units | Correct at this unit | Stable | Stable and consistent |
| --- | ---: | ---: | ---: | ---: |
| One person, one origin, one A/B order | 9,216 | 4,420 | 4,501 | 4,501 |
| One person, one origin, both orders | 4,608 | 1,651 | 1,698 | 1,657 |
| Both people, one origin, both orders | 2,304 | 362 | 372 | 362 |
| Both people, both origins, both orders | 1,152 | 114 | 114 | 114 |

Thus 81 single comparisons stayed wrong across the complete panel.
The 67 above restrict to perfect protection. The last row shows
zero observed false passes for the **destination**. Sixteen of the
114 still failed protection. Only 98 passed the exchange endpoint.

We observed Reset before specifying the check. The other archived
routes share many answers and inputs with it. [Each route](stability_units.csv)
used 16 destination choices per pair in the following comparison.

| Route | Pairs | Correct | Stable | Stable and consistent |
| --- | ---: | ---: | ---: | ---: |
| Original | 1,152 | 117 | 119 | 117 |
| Next | 1,152 | 49 | 50 | 49 |
| Reset | 1,152 | 114 | 114 | 114 |
| Supplied, original order | 1,152 | 113 | 113 | 113 |
| Supplied, shifted order | 1,152 | 46 | 47 | 46 |
| Development, supplied, shift 0 | 384 | 27 | 28 | 27 |
| Development, supplied, shift 1 | 384 | 14 | 14 | 14 |
| Development, supplied, shift 2 | 384 | 16 | 16 | 16 |
| Development, supplied, shift 3 | 384 | 7 | 7 | 7 |

The stronger relation admitted no wrong destinations on these
crossings. **A systematic reversal would be invisible.** Invert all
sixteen names. Both checks retain their decisions and every perfect
pair now has all sixteen destination answers wrong. The [test](../../tests/test_row_order_stability.py)
includes this synthetic counterexample. A future study needs an
independent way to anchor which name belongs to which person.

## Could fewer answers suffice?

Use the stronger relation on the specified subsets, then compare to
the full sixteen on Reset. All 114 true destination successes survive
each subset. We counted all [partial checks](stability_screens.csv)
using existing answers. All 64 choices were collected per crossing.

| Origins | Option orders | Answers inspected | Passed check | Any destination miss in 16 | Any protection miss in 48 |
| --- | --- | ---: | ---: | ---: | ---: |
| First | First | 4 | 226 | 112 | 32 |
| First | Second | 4 | 305 | 191 | 63 |
| Second | First | 4 | 324 | 210 | 51 |
| Second | Second | 4 | 230 | 116 | 33 |
| Both | First | 8 | 184 | 70 | 23 |
| Both | Second | 8 | 154 | 40 | 23 |
| Both | Both | 16 | 114 | 0 | 16 |

The two failure columns can overlap. Smaller comparisons make useful
rejection tests because a violation cannot be repaired by observing
more answers on that same crossing. They do not predict how a new
update, a new wording or another model will behave. To test learning,
freeze the unit before selecting any updates and score protection
independently. To test the address itself, rotate the stored start and
track whether the same cases follow the visible name at ON/OFF or at
the new first address.
