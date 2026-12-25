# Diagnostics registered before training

These checks interpret the [two primary comparisons](PROTOCOL.md). They have
no vote in either decision. We wrote this list during acquisition endpoint
qualification, before measuring the copy screen, fitting the candidates or
opening either evaluation panel.

1. Reconstruct the training draws, prompt hashes and the first-step loss
   from the six report lines, intact teacher answers and exact-copy A/B
   logits. Check that the selected model has exactly one continuation.
   Replay Adam from the stored gradients as one uninterrupted trajectory.
   This checks optimizer accounting without re-running the backbone.
2. Count ties at the minimum and compare the selected pool at one and
   four updates in each draw. Also report how often the early winner is
   still among the minima at four. Compare late selection with the early
   winner continued to four using the same scoring directions. The latter
   requires six updates to deploy. It is not a four-update result.
3. For each scoring draw and all three candidates, include the inspection
   counts, scoring performance at two and four and the size of the spread
   within that draw. Report whether the chosen candidate is among the best
   on **complete transfers**. This view of the scoring key is retrospective.
   It can neither pick a candidate nor change the recorded decision.
4. Repeat the two comparisons omitting one training seed at a time, rebuilding
   the winner frequencies, and then omitting one scoring noun at a time with
   the original choices fixed. Use every eligible table of every remaining
   noun. These checks expose concentration and do not estimate independent
   uncertainty intervals. Seeds reuse the same panel and can share examples.
5. Tabulate per-direction repairs and regressions, including loss of any of
   the three non-destination rows. Count shared errors that escape inspection.
   Contrast complete moves with destination-only accuracy. Distinguish the
   48 evaluated candidate checkpoints from the eight actual early decisions.
6. Count training, screening, calibration, replay and inspection work
   separately. Report both the experimental measurement cost and the
   operational cost per draw. No latency or general retention claim.
