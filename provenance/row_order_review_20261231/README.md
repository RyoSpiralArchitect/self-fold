# Which answers did the reader actually compute?

[Study 35](../row_order_20261226/RESULTS.md) compared a supplied report with
what the model wrote. On the new nouns each distinct input was read, including
incorrect reports. When a supplied and a generated report gave the same input
to the same operation, the collector shared the result. Agreement in that case
follows from reuse. It provides no independent evidence of repeatability.

## Reading budget on eight new nouns

The schedule covered 1,152 sources × 4 commands × 16 routes × 8 decisions.
The 16 routes comprised ten joins to an edited state, five edits from text
alone and one read of the edited state alone. Only routes with identical text
and the same operation within one source and command shared answers.

| Accounting unit | Decisions |
| --- | ---: |
| Scheduled, after expanding shared reads | 589,824 |
| Stored in measured cells | 280,800 |
| Reused by identical inputs | 309,024 |

The scoring denominator remains 1,152 **pairs**. A complete exchange requires
both internal origins, both visible assignments, both owners and both answer
orders. These reuse measurements. The 12 to 98 improvement after changing
the writing order and restoring the display includes 87 gains and one loss.
The destination alone went from 117 to 114, while the other three rows
went from 357 to 966. See [the paired comparison](../row_order_20261226/RESULTS.md#what-the-87-gains-recovered).

## Literal writing checks

The [archived development scorer](../../experiments/relay_distillation/row_order_writer_scores.py)
compared lists of lines. That can ignore a final newline. The supplemental
check compares the entire string including line endings against the requested
four lines for every one of the 4,224 development reports. All flags agree
with the archive, with 3,679 exact strings. The [new-noun scorer](../../experiments/relay_distillation/row_order_test_scores.py)
already used literal equality.

The request starting one line later missed 14 of 1,152 individual reports
on the new nouns. Nine involved *wide / narrow*. In eight cases the model
wrote *narrow* first instead of *wide* (assignment 10). The ninth went
the other way (assignment 05). The remaining five were three *black*
and two *red* starts on assignment 05. [Writing comparison](../row_order_20261226/NEW_WRITING.md)

Run this read-only check from the repository root alongside the
[original replay](../row_order_20261226/REPLAY.md).

```bash
PYTHONPATH=src:scripts:. python3 -S -m provenance.row_order_review_20261231.audit
```

## 日本語

同じ人、同じ指示、同じ操作で、用意した報告と生成した報告が一字一句同じなら、
一回の読み出しを共有した。新しい8名詞の延べ589,824判断のうち、
実測は280,800判断で、309,024判断はその再利用だった。
この一致だけでは、別々に読んでも同じ結果になるかは分からない。

開発用の4,224通は末尾の改行も含めて再判定し、全件で元の採点と一致した。
新しい名詞で一行ずらしても誤った14通中9通は *wide / narrow* だった。
そのうち8通は *wide* と書くところを *narrow* と書き、残る1通では逆に誤った。
報告を交換しても通る対は12から98に増えたが、指定行を正しく答えた対は117から114に減った。
改善の中心は他の3行を取り戻したことにある。
