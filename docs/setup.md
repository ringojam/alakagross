# alakagross

Pokémon Champions（Showdown 上のレギュレーション M-D、シングル BSS）を対象に、
対戦 AI を段階的に開発するプロジェクトです。将来は確率推論、ゲーム木探索、
強化学習などを実装し、その技術を FX などの意思決定問題へ応用することを目標にしています。

現在は **Phase 2B：推論モデルの改善・行動予測・Bayesian AI** が完了した段階です（Phase 3 は未着手）。
Phase 2A の推論エンジン（相手の選出・持ち物・特性・技・能力ポイント・性格の事後分布を、観測できる情報だけから更新する）を
意思決定に接続し、相手の型の事後分布と行動確率にもとづいて行動を選ぶ方策（`belief_prior`、`bayesian`、`bayesian_predictive`）を追加しました。
6 チームの全 15 組で各 1,200 試合を評価した結果、新規方策は `tactical` と互角でした（差は有意ではありません）。
ダメージ推定は場の天候（晴れ・雨・砂嵐・雪）を反映します。
対戦は 20 ターンを終えても決着していなければ引き分けです（実機の 20 分ルールの近似）。
詳細は [docs/phases/phase_02b.md](phases/phase_02b.md)
（Phase 2A は [phase_02a.md](phases/phase_02a.md)、Phase 1 は [phase_01.md](phases/phase_01.md)、Phase 0 は [phase_00.md](phases/phase_00.md)）を参照してください。

## 構成

| 要素 | 内容 |
|---|---|
| 開発 OS | Windows 11 + WSL2 Ubuntu 24.04 |
| Showdown | smogon/pokemon-showdown `24c80eefdadc02bbcac1d3a3e69c9f89dad244f7`、Node.js 22.24.0 |
| フォーマット | `gen9championsbssregmd`（[Gen 9 Champions] BSS Reg M-D） |
| Agent | Python 3.11.18（Docker 内）、poke-env 0.17.0、uv 0.13.14 |
| パッケージ | `decision_ai`（src レイアウト） |

Docker Compose のサービス構成：

- `showdown`：ローカル学習専用の Showdown サーバーです。ポートを公開せず、
  インターネットに出られない内部ネットワーク `battle` にのみ接続します。
- `agent`：Python 実行環境で、VSCode Dev Container としても使います。
  リポジトリを `/workspace` にマウントします。

## セットアップ（この手順だけで再構築できます）

前提：WSL2 Ubuntu 上の Docker Engine と Docker Compose v2。ホスト側に Python や Node.js は不要です。

```bash
git clone <this repo> alakagross && cd alakagross
cp .env.example .env          # 任意（既定値のままでも動きます）
docker compose build          # showdown（固定 SHA を取得してビルド）→ agent
docker compose up -d          # showdown が healthy になってから agent が起動します
docker compose ps             # showdown が (healthy) であることを確認
```

ホストの UID/GID が 1000 以外の場合は、`.env` の `USER_UID` / `USER_GID` を合わせてください。
`outputs/` に書き込まれるファイルの所有者に影響します。

### VSCode Dev Containers

リポジトリを開き、「Dev Containers: Reopen in Container」を実行します。
`agent` サービスに接続され、`showdown` も一緒に起動します。
インタプリタは `/opt/venv/bin/python` です。

## 使い方

コマンドは agent コンテナ内で実行します。ホストからは
`docker compose exec agent <command>` を前に付けます。

```bash
python -m decision_ai.cli healthcheck          # WebSocket 接続、フォーマット存在、コミット一致の確認
python -m decision_ai.cli validate-teams       # teams.toml の全パーティを Showdown の Team Validator で検証
python -m decision_ai.cli verify-champions     # Champions と SV のデータ差分検証（Phase 0C）

python -m decision_ai.cli battle --count 1                 # 対戦（既定はランダム vs ランダム、team_a vs team_b）
python -m decision_ai.cli battle --count 100 --save-replays
python -m decision_ai.cli battle --policy-a tactical --policy-b random --count 1000 --concurrency 4
python -m decision_ai.cli battle --team-a team_d --team-b team_e --policy-a type_aware --explain

# 総当たり評価（チーム入れ替え・挑戦側入れ替え・自己対戦を含む）
python -m decision_ai.cli evaluate --policies random,attack_random,max_power,type_aware,tactical \
    --team-pairs team_a:team_b --count-per-assignment 250 --concurrency 4

# 判断ログからデータセットを作る（複数 run を統合可）、検証する
python -m decision_ai.cli dataset build --run-dir outputs/runs --output outputs/datasets/ds1
python -m decision_ai.cli dataset validate --input outputs/datasets/ds1
python -m decision_ai.cli benchmark --count 1000 --concurrency 4
python -m decision_ai.cli benchmark --count 1000 --concurrency 1,2,4,8,16   # 並列数を順に測定

# 推論結果を使う方策（Phase 2B）。判断の前に推論を更新し、読み取り専用のスナップショットを方策に渡します
python -m decision_ai.cli battle --policy-a bayesian --policy-b tactical --count 10 --concurrency 2
python -m decision_ai.cli battle --policy-a bayesian_predictive --policy-b bayesian --count 10 --concurrency 2 --explain
python -m decision_ai.cli battle --policy-a bayesian --bayesian-config configs/policies/bayesian.toml --inference-config configs/inference/default.toml

# 確率推論（Phase 2A）。--inference は観測専用で、既存方策の行動には影響しません
python -m decision_ai.cli battle --count 10 --inference                     # 対戦しながらオンライン推論
python -m decision_ai.cli battle --count 10 --inference --inference-config configs/inference/default.toml
python -m decision_ai.cli inference replay --run-dir outputs/runs/<run_id>  # 保存ログからオフライン推論
python -m decision_ai.cli inference replay --run-dir outputs/runs/<run_id> --compare-online  # オンラインとの一致検証
python -m decision_ai.cli inference evaluate --config configs/inference/evaluation.toml     # 精度評価とアブレーション
python -m decision_ai.cli inference evaluate --config configs/inference/evaluation.toml --merge-partial  # 中断した評価の完了分だけを集計
python -m decision_ai.cli inference benchmark --hypotheses 64,256,1024 --run-dir outputs/runs/<run_id>
python -m decision_ai.cli validate-teams --teams-dir teams/champions/reg_md_eval            # 評価用チームの検証
```

主なオプション：

- `--seed`：Python 側方策の乱数シード
- `--timeout`：1 試合あたりのタイムアウト（秒）
- `--max-turns`：このターン数を終えても決着していなければ引き分け（既定 20、0 で無制限。`battle`、`benchmark`、`evaluate`）
- `--policy-a` / `--policy-b`：`random`、`attack_random`、`max_power`、`type_aware`、`tactical`、
  `belief_prior`、`bayesian`、`bayesian_predictive`（後の 3 つは推論を自動で有効にします）
- `--team-a` / `--team-b`：`teams/champions/reg_md/teams.toml` のチーム名、またはファイルパス
- `--select-a 1,2,3` / `--select-b 1,2,3`：固定選出するスロット（先頭が先発）。省略時は teams.toml の固定選出
- `--tactical-config`：TacticalPolicy の係数ファイル（既定 `configs/policies/tactical.toml`）
- `--bayesian-config`：推論を使う方策の設定（標本数、時間予算、行動モデル。既定 `configs/policies/bayesian.toml`）
- `--inference-config`：推論の設定。推論を使う方策にも適用されます
- `--explain`：判断ごとの方策の説明（スコア内訳）を `decisions.jsonl` の `policy_info` に記録
- `--save-replays`：HTML リプレイも保存
- `battle` の `--no-protocol` / `--no-decisions`：プロトコルログ・判断記録を保存しない
- `benchmark` の `--save-protocol` / `--save-decisions`：プロトコルログ・判断記録を保存する

出力先は `outputs/runs/<run_id>/` です。

| ファイル | 内容 |
|---|---|
| `battles.jsonl` | 1 試合 1 行の結果 |
| `decisions.jsonl` | 判断ごとの観測・合法手・選択した行動 |
| `protocol/<battle_id>.<a\|b>.log` | 各プレイヤーが受信した生プロトコル |
| `replays/` | HTML リプレイ（`--save-replays` 指定時） |
| `run_meta.json` / `summary.json` | 実行条件（方策の設定とハッシュ、チーム、選出）と集計 |

評価の出力先は `outputs/evaluations/<evaluation_id>/`（`evaluation_meta.json`、`matches.jsonl`、
`matchup_matrix.csv`、`matchup_details.csv`、`ratings.csv`、`metrics.json`、`report.md`）、
データセットは `dataset build --output` で指定したディレクトリ（`train/val/test.jsonl`、
`quarantine.jsonl`、`manifest.json`）です。

推論の出力先は `outputs/inference/<inference_id>/` です（オンライン推論では対戦の run_id と同じ名前）。

| ファイル | 内容 |
|---|---|
| `inference_meta.json` | 推論設定とハッシュ、事前分布の種類とコーパス、モード（online / offline） |
| `beliefs.jsonl` | 判断ごと（と試合終了時）の信念状態の要約（上位の値と上位仮説のみ。全分布は既定では保存しない） |
| `evidence.jsonl` | 適用した Evidence（種類、精度区分、行番号、適用・除外の理由） |
| `metrics.json` / `report.md` | `inference evaluate` / `benchmark` の集計 |

推論設定は `configs/inference/*.toml`（`default.toml`、`likelihood.toml`、`priors.toml`、`evaluation.toml`）です。

ホスト側から Showdown コンテナの CPU とメモリも含めて測るときは、次のスクリプトを使います。

```bash
scripts/benchmark_matrix.sh 1000 1,2,4,8,16    # docker stats を併用。outputs/benchmarks/matrix-*/SUMMARY.md に集計
```

## テスト

```bash
docker compose exec agent pytest tests/unit          # ユニットテスト（サーバー不要）
docker compose exec agent pytest tests/integration   # 結合テスト（稼働中の showdown が必要）
docker compose exec agent ruff check src tests && docker compose exec agent ruff format --check src tests
scripts/restart_check.sh                             # ホストで実行：コンテナ再起動後の再実行テスト
```

## 安全性

- Showdown はポートを公開せず、外向き通信のない内部ネットワークに置いています。
  `config.js` で loginserver を到達不能なアドレスにし、backdoor と REPL を無効にしています。
- agent はゲストログイン（`/trn name,0,`）のみ使います。認証 URL には到達不能なアドレスを設定しています。
- 接続先 URL は `ws://`、パス `/showdown/websocket`、公開 Showdown ホスト以外、の条件で検査します。
  コンテナ内から `localhost` を指定すると、agent 自身を指してしまうため拒否します。

## ディレクトリ

```
docker/showdown/   Showdown イメージ（固定 SHA、config、healthcheck、データエクスポート）
docker/agent/      agent イメージ（Python 3.11 + uv）
src/decision_ai/   本体（battle: 通信・観測・記録 / agents: 意思決定 / champions: データ参照と互換レイヤー
                   / evaluation: 評価 / datasets: 学習データ / inference: 確率推論）
configs/policies/  方策の係数ファイル（tactical.toml、bayesian.toml）
configs/inference/ 確率推論の設定（既定値、尤度、事前分布、評価）
teams/champions/reg_md/  固定パーティ（7 チーム、teams.toml にスタイル・目的・固定選出・ハッシュ。
                         team_f は受けループで、評価では代わりに team_g を使う）
teams/champions/reg_md_eval/  推論評価用パーティ（6 チーム。事前分布のコーパスには入れない）
tests/unit, tests/integration
scripts/           ホスト側スクリプト（ベンチマーク、再起動テスト）
docs/              アーキテクチャ、ロードマップ、フェーズ記録
```
