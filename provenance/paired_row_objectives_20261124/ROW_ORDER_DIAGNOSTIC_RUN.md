# 固定writerの行順診断をFurnaceで実行する計画

[診断の事前登録](ROW_ORDER_DIAGNOSTIC_PLAN.md)に従い、PR #44の `combined` 最終adapterで、行順の要求を変えると座標値の誤りが減るかを調べる。主要パネルは `fresh`、副次パネルは `previous`。batch order 257、258、259を個別に扱う。今回は実行手順を固定するところまで。将来の実行は凍結重みの推論に限り、独立資格試験は未開封のままとする。

## 入力と実行環境

| 入力 | 固定するもの |
| --- | --- |
| ソース | レビュー済みのマージコミットの完全SHA。全trackedファイルが揃ったclean checkoutを使う。 |
| PR #44アーカイブ | `run_20261130/produce.tar.gz`。展開後の `closed.json` の SHA-256 は `c76b32589f89cce20206993bc8758a022e2dfb2108e150b6a4bfa09fde425e1d`。 |
| writer | 展開先の `{257,258,259}/combined.npz`。`fits_closed.json` と `closed.json` の記録に個別に照合する。 |
| Gemma | PR #44と同じローカルのGemma-2-2B-IT snapshot `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8`。runnerがモデル・hostのidentityとbackbone SHA-256を照合する。 |
| 凍結済み第二編集・後続読者 | リポジトリにあるPR #42の公開アーカイブ (`provenance/paired_writer_20261123/produce`) と参照元の公開ファイル。runnerが固定入力のハッシュを照合する。 |
| GPU環境 | FurnaceのRTX 5090。PR #44と同じTorch `2.13.0+cu132`、Transformers `4.57.1`、CUDA BF16。8件バッチ、greedy decode、native EOSまたは160新規トークン。 |

## 1. CPUで照合する

リポジトリのルートで実行する。アーカイブの展開先と再採点結果はリポジトリの外に置く。シェル変数 `archive_dir` は次の段階でも使う。

```sh
set -eu
study=provenance/paired_row_objectives_20261124
archive_dir=$(mktemp -d)
tar -xzf "$study/run_20261130/produce.tar.gz" -C "$archive_dir"
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src python -m unittest discover -s tests -p 'test_*row_order*.py'
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src python scripts/diagnose_paired_row_order.py \
  --archive "$archive_dir" > "$archive_dir/diagnostic_archive_replay.json"
python - "$archive_dir/diagnostic_archive_replay.json" "$study/run_20261130/summary.json" <<'PY'
import json
from pathlib import Path
import sys

replay, published = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
assert set(replay) == {"257", "258", "259"}
for seed, panels in replay.items():
    assert set(panels) == {"fresh", "previous"}
    for panel, row in panels.items():
        expected = published["metrics"][seed][panel]["combined"]
        cells = [row["cells"][str(i)]["legacy"] for i in range(4)]
        assert sum(c["counts"]["normalized_rows_ok"] for c in cells) == expected["four_row_reports"]
        assert [c["both_donors_normalized_rows_ok"] for c in cells] == expected["by_order"]["rows"]
        assert [c["archived_native_metrics"]["both_donors_followups_ok"] for c in cells] == expected["by_order"]["final"]
print("PR #44 parity: 3 batch orders × 2 panels × 4 input rotations")
PY
```

CPU合成テスト、アーカイブのハッシュ照合、公開集計との照合が全部通った時点で次に進む。`fresh` の両donorの4行保持は、正規表示で各24/24、最初の行を末尾に移す表示で8、9、9/24。CPUで再確認できるのは保存済み報告の採点と後続判断の記録である。

## 2. 将来の固定重み推論

`SOURCE_SEAL` にレビュー済みの完全SHA、`GEMMA_CHECKPOINT` にFurnaceのローカルsnapshot、`NEW_OUTPUT` にリポジトリ外の未作成ディレクトリの絶対パスを設定する。ログも出力先の外に置く。

```sh
: "${SOURCE_SEAL:?Set SOURCE_SEAL to the reviewed merge commit}"
: "${GEMMA_CHECKPOINT:?Set GEMMA_CHECKPOINT to the PR 44 local snapshot}"
: "${NEW_OUTPUT:?Set NEW_OUTPUT to a new absolute output path}"
: "${archive_dir:?Complete the CPU archive replay first}"
test "$(git rev-parse HEAD)" = "$SOURCE_SEAL"
test -z "$(git status --porcelain)"
test ! -e "$NEW_OUTPUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHONPATH=src python scripts/diagnose_paired_row_order.py \
  --run "$NEW_OUTPUT" --archive "$archive_dir" \
  --checkpoint "$GEMMA_CHECKPOINT" --seal "$SOURCE_SEAL" \
  > "$NEW_OUTPUT.log" 2>&1
```

1 batch orderあたり384入力×9条件で3,456生成。全体で10,368生成のうち1,152件が元プロンプト、4,608件が交差した5行、4,608件が単独座標。各batch orderで元の生成を先に照合する。入力、host、または元のプロンプト・トークン列・テキスト・停止理由の照合に失敗したら打ち切る。ログで失敗箇所を確認し、元の生成が一致しなければbatch orderと報告IDを記録する。部分出力を保持し、再試行は差異を解消した後に新しいディレクトリで行う。新形式でのtoken capや形式不備は記録して分母に残す。

`binding.json`、`prompts.json`、`host.json`、各batch orderの `reports.jsonl` と `scores.jsonl`、`summary.json`、`closed.json` が揃ってから結果を読む。`closed.json` のファイルハッシュを照合し、各batch orderに3,456件、各パネル×入力回転×条件セルに48報告と24 donor対があることを確認する。

## 3. 結果で次の作戦を選ぶ

`fresh` の16セルをbatch orderごとに示し、`previous` は同じ表を別に出す。`i = 1` の `report_0` から `report_1` の同一donorの改善・悪化をまず確認する。入力正規順で出力順だけを変えた `i = 0` の同じ差分も示す。入力回転と要求出力順の組み合わせを見るため、同じ割り当て・donorの4セルで `[成功(1,1) − 成功(1,0)] − [成功(0,1) − 成功(0,0)]` を、4座標値の成功と要求順込みの成功について集計する。元の `legacy` と新文面の正規順、入力正規順での単独座標も確認する。

該当座標での条件付き比較と、全24割り当てを分母とする結果を併記する。`report_1` で座標値が回復した場合は、`by_report_1_row_order` で実際に入力順を守ったかを確認する。要求の変更で座標値が回復しても、実際の報告順が入力順に合った例だけを、入力順で書き出せた事例として数える。この条件付き集計は実際に起きた回復の記述に使い、要求順の効果は全件を含む対応比較で評価する。

| 観察 | 次の作戦 |
| --- | --- |
| 同じ入力で正規順5行の値が誤り、実際に入力順に従った5行と単独座標で回復する | 入力順のラベル付き出力と外部での行整列を次の候補にする。要求だけを変えて順序に従わず回復した例も含め、次の比較では指示文と先行生成行の影響を分ける。 |
| 入力表示を動かすと、入力順5行と単独座標で同じ座標の値が誤る | どの座標がどの表示位置で落ちるかを割り当て単位で確認する。次の比較では出力形式を固定し、行ラベルの手掛かりと表示位置を独立に操作する。 |
| 座標やbatch orderによって上の挙動が混在する | 同じ割り当てと座標に対して観察された両方の件数を残す。再現した座標・表示位置を優先して、入力側と報告側の介入を個別に検証する。 |
| 新形式が正規表示でも崩れる、または元の5行と新文面の正規順で大きな差が出る | 形式・指示文の影響として扱い、順序とアクセスの判断を保留する。次の比較には元の文面に近い対照を加える。 |
| いずれのパターンも反復して見えない | 完了率と座標別件数を出し、同じ開発パネルで改善を断定せずに報告する。 |

要求順に違反した報告の整列による回復は、ラベルと値を維持したまま別に集計する。4行の保持、`default`、後続判断をそれぞれ確認し、単独質問から内部過程までは同定しない。次の介入を選ぶ前に、3 batch orderの一致と不一致、および各パネルの対照を記録する。
