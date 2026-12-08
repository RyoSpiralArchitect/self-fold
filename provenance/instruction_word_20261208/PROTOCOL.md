# Can the state of “row” or “default” redirect the edit when transferred with its row name?

Fixed before acquisition. In the [preceding experiment](../address_token_20261208/RESULTS.md), moving the two ON/OFF positions restored the old row on 13 of 16 directed exchanges. On the new row, two of the 32 choices that needed to change favored the new default. Neither survived both answer orders within an exchange. Here we add one contextualized instruction word to the same two address positions and ask whether that produces the complete intended table.

## Locked inputs

Use the [existing 16 comparisons](../address_token_20261208/panel.json). Each intact endpoint edit was fully correct in the same opposed-report setting. Use both donors of each pair and both directions listed in the panel. Retain the archived reports, row order, question wording and answer order. The panel covers four known tables, one clause order and six paired report presentations. Twelve distinct inputs remain after collapsing identical ordered report texts, table and directed pair of addresses. Swapping only the first switch, only the second, or both occurs in eight, six and two units, respectively.

| Prior artifact | SHA-256 |
| --- | --- |
| [Panel](../address_token_20261208/panel.json) | `6227cb5a48d29ffaadb0d187e4199cab4f7d584ce61d02626a32054bfd3c1205` |
| [Scored outcomes](../address_token_20261208/result.json) | `41e923e3119fbc6733ba3a83a4cdc932f458dbd4dc362addbf3d02621a1670ea` |
| [Native judgments](../address_token_20261208/native/records.jsonl.gz) | `7233971d257e318e6679bdf9a0d13a519636709cc2500a842558e0060d562f68` |
| [Native runtime](../address_token_20261208/native/runtime.json) | `8874542fadf34bc62e1faa2c862a7a0b0fd2ce7c47b2f933b7d98606a932c907` |

## Three paired interventions

Use the same frozen Gemma 2 9B IT receiver and original token embeddings. For each donor, independently edit addresses i and j from the same original report. At query time, keep the opposing donor's report prefix. Take the recipient cache from i. At every layer copy keys and values from the same donor's edit j at the indicated positions.

| Condition | Absolute positions copied | Edit-relative offsets |
| --- | --- | --- |
| Row name alone (`address2`) | 396, 398 | 4, 6 |
| Row name and “row” (`address_row`) | 396, 398, 399 | 4, 6, 7 |
| Row name and “default” (`address_default`) | 396, 398, 403 | 4, 6, 11 |

Verify the live tokenizer against the four archived edit commands. Check that offsets 4 and 6 name the two switches, that offset 5 is the slash, and that offsets 7 and 11 decode to “row” (token 2172) and “default” (3097), respectively. These two extra words are identical in every command, although their contextualized states can depend on the preceding address. Their physical indices equal the initial physical cache length plus the edit-relative offsets. Only the specified cached positions are exchanged. Check exact equality of the copied positions to the source and of every remaining position to the recipient, including the final eight positions (406–413). Start questions at position 414 and leave subsequent instruction states as originally computed.

There are 16 directed exchanges × 2 donors × 4 row questions × 2 answer orders = 256 choices per condition, or 768 fresh native choices total. No fitting or new report generation. Require exact replay of all 256 address-only control choices, including both logits, greedy token and corresponding cache hashes, on the 32 donor records before interpreting either additional position.

## Scoring

The predicted edited map assigns this donor's default to j alone. A complete transfer requires both donors to produce that map on all four rows in both A/B orders (16/16). Record how often each component holds in the same exchange: the old row i returns to its original action (4/4), the new row j selects this donor's default (4/4), and the other two rows keep their original actions (8/8). Also score the joint preservation of the three rows other than j (12/12). Count strict matches to the recipient's edited map, the original table, and a table containing both edits. Retain mixed outputs and ties. Use the sign of the A/B logit difference mapped back to physical action identity. Equal logits fail the affected strict criterion.

For each of i and j, only the donor whose default differs from the row's original value must actually switch. Score both answer orders for that donor, giving 32 discriminating choices per row and condition. For example, the OFF/ON to ON/ON exchange in table `train-1-05` begins with maple pegs in both rows. For the cedar-default donor, OFF/ON should return to maple and ON/ON should become cedar for either answer order. For the maple-default donor, both rows should continue to give maple.

For both added words report counts of complete transfer and each component, paired gains and losses relative to the address-only control, and the paired comparison between the two words. In the old-row and new-row discriminating choices, report source-favoring votes, recipient-favoring votes, ties, and descriptive changes in paired source-oriented margins. Report per-table and distinct-input counts. Treat repeated cues and reciprocal directions as repeated observations. The archived address-only reference is 0/16 complete, 13/16 old row restored, 0/16 new row written, and 16/16 other two rows retained. Its informative choices are 26/32 old and 2/32 new.

The full-transfer test asks whether the selected contextualized positions suffice in this fixed cache and panel. Recovery on just one row, one donor, or one answer order is a distinct outcome. An improvement in the margin alone does not count as a transferred edit.
