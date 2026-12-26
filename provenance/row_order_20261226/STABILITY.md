# Can we check the edited row without knowing the default?

Retrospective analysis of study 35, added after writing the first
[results](RESULTS.md). No training, inference, new data, or changes
to any earlier scoring rule. The reports, edits and other endpoint
scores have all been seen.

## What prompted this check

In the Reset condition we held the internal edit fixed and compared
the two reports of complementary tables. At the edited address only,
each person should give the same physical answer under both tables.
Each pair gives eight comparisons across the two internal origins,
two people and two A/B orders. We observed 114 pairs stable in all
eight comparisons. These were exactly the 114 pairs with 16 correct
destination answers. At the level of one comparison the answer could
stay wrong twice. This suggested a check on the model's own answers.

## Questions fixed before extending that recount to the other routes

1. Does this coincidence hold at smaller units? Compare a single
   destination choice across the two displays, both A/B orders for
   one person at one origin, both people at that origin, then the
   whole crossing. Count stable but wrong cases at each unit relative
   to the answers checked at that unit. Use both origins separately.
2. What would a partial check miss? Use both people and reports with
   one fixed answer order at one origin (four choices). Repeat with
   the other origin included (eight), then require both orders
   (sixteen). Report both ways of choosing the origin and option
   order. At each budget count how many surviving pairs fail at least
   one of the sixteen destination questions. Count failures on the
   three other rows separately. Use the same pairs regardless of
   writing accuracy. For self-written reports also count the survivors
   that fail the registered endpoint.
3. Compare two checks. Stability requires each answer to stay fixed
   across the two displays. The stronger check also requires the two
   people to choose opposite names, and each person to keep their
   choice across the tested origins and answer orders. Neither check
   uses a gold default or the correctness of any report. Ties fail.
   Both checks must give identical decisions if all destination
   answers are inverted. This symmetry leaves a simultaneous reversal
   of both people's defaults undetectable.
4. Repeat on the five new-noun routes and on each of the four supplied
   display orders in development. Use only complementary assignments
   for these comparisons. Do not pool the routes. For the main Reset
   result, count which way destination answers move with a display
   swap when all four reports are exact and all 48 other answers
   are correct. Preserve the denominator before any such restriction.

The reduced checks use subsets of the same answers as the endpoint.
Their cost is the number of scheduled destination choices inspected
after writing and editing. Every choice was already collected. These
are failure screens on paired data, with two people and two visible
reports available. They cannot certify the default of one person or
forecast a subsequent update. The two origins are ordered by numeric
mask, the smaller first. A/B choices are converted back to physical
names before comparison. Only the exact recorded strings are used.
