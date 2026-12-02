# Physical table splits and native scoring

Use eight new two-action menus. Each of the sixteen full action names differs from the historical writer vocabulary. The structured controller uses the original sixteen one-hot addresses. A fresh frozen Gemma 2 2B native bank binds these addresses to the new full names; the final model sees the stored lexical action and the two named options. This is transfer to new named tables under familiar four-row semantics. The eight menus are shared across acquisition, validation and final panels.

Use all fourteen mixed tables per menu. Keep each four-bit pattern and its complement together, with a deterministic menu-balanced allocation of six patterns to acquisition and four apiece to validation and final. The acquisition pool has 48 distinct tables, validation has 32 and final has 32. Each split includes both 2:2 and 1:3 or 3:1 assignments. Every table has both default donors. All presentations and both donors of a table belong to the same split. Across menus the raw bit patterns recur while the actions occupying those coordinates differ.

The two acquisition displays are the first two rotations of (0,3,2,1). For each validation and final table, evaluate one of the other two rotations plus canonical input as a paired display control. Assign those target rotations using menu parity and complement direction. All outputs request canonical order. Thus one target panel has 32 donor pairs: 32 tables, each in one target order. The canonical panel asks for the same policy on the same table under the familiar display. The input-order support during adaptation and the target orders are disjoint. All four rotated orders have previously been used for development with other action names.

Use the pinned frozen 2B native reader and score all 256 combinations of eight menus, sixteen action rows, and two answer orders on the fresh action vocabulary. Apply the frozen second edit with the fourteen nonconstant masks to each emitted report. Score both displayed A/B mappings in four worlds per mask, yielding 112 judgments per donor. Before inspecting candidate or active-selection outcomes, report the direct-state and exact-text ceilings on every split. Retain all menus and all trials. A strict whole-panel inference about row preservation and follow-through requires complete anchors throughout; a lower ceiling is an instrument limitation in the affected panel.

Run the fresh native bank once with PYTHONPATH=src:scripts and OMP_NUM_THREADS=1:

```sh
python scripts/active9_tables.py --capture-bank "$NEW_BANK" --checkpoint "$PINNED_2B_SNAPSHOT"
python scripts/active9_tables.py --bank "$NEW_BANK"
```
