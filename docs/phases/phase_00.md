# Phase 0：Pokémon Champions 自動対戦基盤

- 状態：**完了**（2026-12-12）
- 目的：AI の強さではなく、正確で安定した自動対戦基盤を作ること
- 本書の数値は、すべて 2026-12-12 に下記の環境で実測したものです（`outputs/` 配下の実行結果から転記し、`run_id` を併記）。

## 1. 完了条件

| 完了条件 | 結果 | 根拠 |
|---|---|---|
| Docker Compose で環境を構築できる | ✅ | `docker compose down --rmi all` の後、`build --no-cache` → `up -d` で再構築し、showdown が healthy になることを確認 |
| Showdown と agent が接続できる | ✅ | `healthcheck`：`connected: true`、challstr まで約 3〜5 ms |
| レギュレーション M-D の対戦であることを確認済み | ✅ | サーバーのフォーマット一覧に `gen9championsbssregmd` があり、対戦ログに `|tier|[Gen 9 Champions] BSS Reg M-D` が出る。`verify-champions` は 15 項目すべて合格 |
| 6 体構築から 3 体を選出できる | ✅ | `|teamsize|p1|3`、`|teamsize|p2|3`。選出後のリクエストは常に 3 体。出場したポケモンは選出した 3 体に含まれる（テスト 6、100 試合版でも全件確認） |
| 合法なパーティが 2 種類ある | ✅ | `validate-teams`（サーバーの TeamValidator）で 2 種とも valid。CLI の `validate-team` でも確認 |
| AI 同士の自動対戦ができる | ✅ | `battle --count 1`、`--count 100` |
| 100 試合がすべて正常終了する | ✅ | `battle-20261212T054201Z-938e`：100 試合中 100 試合が正常終了、エラー 0 |
| 不正行動が 0 件 | ✅ | 上記 100 試合とベンチマーク 5,000 試合で `invalid_action_count` の合計が 0（`[Unavailable choice]` も 0） |
| 勝利・敗北・引き分けの集計が正しい | ✅ | 100 試合版で、プロトコルの `|win|` から独立に集計した結果（A 15、B 85、引き分け 0）がレコードおよび `summary.json` と完全一致。A/B 双方の視点も一致 |
| 対戦ログが保存される | ✅ | `battles.jsonl`、`decisions.jsonl`、プロトコルログ（両視点）、HTML リプレイ（テスト 12） |
| メガシンカを確認済み | ✅ | テスト 10：明示的にメガシンカを選ぶ方策で `|-mega|p1a: Dragonite|Dragonite|Dragoninite` と `|-mega|p2a: Metagross|…` を確認 |
| 1,000 試合規模の性能測定結果がある | ✅ | 並列数 1、2、4、8、16 で各 1,000 試合（§7） |
| ユニットテストと結合テストが成功する | ✅ | 54 件成功（ユニット 42、結合 12）。再起動テスト `scripts/restart_check.sh` も成功 |
| README の手順で環境を再構築できる | ✅ | 上記の再構築を README の手順どおりに実施 |

## 2. 実装した機能

- **0A リポジトリ基盤**：README、CLAUDE.md、AGENTS.md、pyproject.toml、uv.lock、.gitignore、
  .env.example、docs 一式。src レイアウトで、パッケージ名は `decision_ai`。
- **0B Docker 環境**
  - `showdown`：smogon/pokemon-showdown を固定 SHA で取得してビルドします。
    ローカル専用の `config.js`（loginserver を到達不能なアドレスに設定、noguestsecurity、backdoor と REPL を無効化）。
    ヘルスチェックは実際の WebSocket で `|challstr|` を待ちます。
    ポートは公開せず、`internal: true` のネットワークにだけ接続します。
    コンテナ内から外部へ通信できない（`EAI_AGAIN`）ことを確認済みです。
  - `agent`：Python 3.11.18、uv 0.13.14、`uv sync --frozen`。
    接続先は `SHOWDOWN_WS_URL` で変更できます（既定は `ws://showdown:8000/showdown/websocket`）。
    URL は検査され、公開ホスト、`wss://`、コンテナ内の `localhost` を拒否します。
  - Dev Container：`agent` サービスをそのまま使い、リポジトリを `/workspace` にマウントします。
- **0C Champions 対応の検証**：`verify-champions`（§8）と、poke-env 互換レイヤー（`champions/data.py`）。
- **0D 固定パーティ**：`teams/champions/reg_md/team_a.txt`、`team_b.txt`。固定選出は先頭 3 体です。
- **0E ランダム方策**：サーバーのリクエストから合法手（技、メガシンカ付きの技、交代、強制交代）を列挙し、一様に選びます。
  シードを指定でき、選出・通常行動・強制交代を区別して扱います。
- **0F 記録**：仕様の 19 項目（run_id から seed まで）に診断用の項目を加えた `battles.jsonl` と、
  判断ごとの `decisions.jsonl`（観測、合法手、選択した行動、`protocol_index`）、プロトコルログ、HTML リプレイ。
- **0G 実行とベンチマーク**：CLI の 5 コマンド、並列数の指定、タイムアウト、異常時のペア再生成、psutil と docker stats による計測。
- **0H テスト**：§5。

## 3. 採用したバージョン

| 対象 | バージョン |
|---|---|
| 開発 OS | Windows 11 + WSL2 Ubuntu 24.04.5 LTS（kernel 6.6.87.2-microsoft-standard-WSL2） |
| Docker / Compose | Docker Engine 29.7.2 / Compose 5.5.1 |
| Pokémon Showdown | `24c80eefdadc02bbcac1d3a3e69c9f89dad244f7`（2026-12-10、package 0.11.11）。BSS Reg M-D はコミット `273d6e767`（"Implement Champions v1.3.0 data"）以降に存在 |
| Node.js | 22.24.0（`node:22.24.0-bookworm-slim@sha256:bb1bfa8e…`）。package.json の `engines.node` は `>=22.18.0` |
| Python | 3.11.18（`python:3.11.18-slim-bookworm@sha256:ef56ae98…`） |
| uv | 0.13.14 |
| poke-env | 0.17.0（websockets 16.1.1 は poke-env 側で固定） |
| その他 | psutil 7.2.2、pytest 9.2.0、pytest-asyncio 1.5.0、ruff 0.17.7、hatchling 1.33.0 |

フォーマット ID：`gen9championsbssregmd`。ソースコード（`config/formats.ts`）、export した
ruleTable、起動後の `|formats|`、対戦中の `|tier|` 行の 4 つで一致を確認しました。
ルールは Flat Rules（Adjust Level = 50、Picked Team Size = Auto → 3、Min Team Size = 6、
Species/Item/Nickname Clause）と VGC Timer で、能力ポイントは合計 66、1 能力あたり最大 32 です。

## 4. アーキテクチャ

[docs/architecture.md](../architecture.md) を参照してください。要点は次のとおりです。

- 合法手はサーバーのリクエストからインデックス指定で作ります（`/choose move 2 mega`、`/choose switch 3`、`/team 1,2,3`）。
- Policy は通信をしません。`ChampionsPlayer` が送信前に合法性を確認し、合法手でなければ送らずに投了して記録します。
- 観測の相手側は公開情報の許可リスト方式です。`protocol_index` により生ログと突き合わせられます。

## 5. テスト結果

`docker compose exec agent pytest tests/unit tests/integration -v` の結果は **54 passed（6.5 秒）** です。
クリーンに再構築した直後に実行しました。出力は `outputs/final_tests.txt` にあります。
ruff check と ruff format --check も問題ありません。

| # | 必須項目 | テスト |
|---|---|---|
| 1 | Showdown の起動確認 | `test_01_03_showdown_up_and_format_listed`、compose のヘルスチェック |
| 2 | WebSocket 接続 | `test_02_websocket_guest_login` |
| 3 | フォーマットの存在確認 | `test_01_03_…`（`|formats|` に `[Gen 9 Champions] BSS Reg M-D`） |
| 4 | パーティ読み込み | `test_both_teams_have_six`、`test_team_hash_is_stable`、`test_stat_points_survive_packing` |
| 5 | パーティの合法性 | `test_05_team_legality`（反例：Toxapex に Scald → 拒否） |
| 6 | 6 体から 3 体の固定選出 | `test_06_11_three_of_six_and_result`、`test_team_preview_request` |
| 7 | 技選択 | `test_07_move_selection` |
| 8 | 通常交代 | `test_08_voluntary_switch`（1 ターン目に指定スロットへ交代したことをプロトコルで確認） |
| 9 | 強制交代 | `test_09_forced_switch`、`test_force_switch_only_healthy_bench` |
| 10 | メガシンカ | `test_10_mega_evolution`（明示的に発生させる）、`test_mega_variants_added_only_when_allowed` |
| 11 | 勝敗の取得 | `test_06_11_…`（`|win|` 行とレコードの一致）、`test_summary_counts` |
| 12 | ログ保存 | `test_12_logs_saved`、`test_writer_outputs` |
| 13 | タイムアウト処理 | `test_13_timeout_and_recovery`（応答しないプレイヤー → 3 秒でタイムアウト → 投了がサーバーに届き対戦終了 → 新しいペアで正常に対戦）、`test_run_one_timeout` |
| 14 | 複数対戦の並列実行 | `test_14_parallel`（12 試合、並列 4） |
| 15 | コンテナ再起動後の再実行 | `scripts/restart_check.sh`（ホストで実行、下記） |
| 16 | 相手の非公開情報の混入防止 | `test_16_no_hidden_info`（実対戦で、相手の使用技の記録が判断時点までのプロトコルに含まれ、相手の能力ポイントと性格が観測に現れない）、`test_opponent_*`（許可リスト、公開済み判定）、`test_leak_check_detects_injected_hidden_info`（検査が混入を検出できることの反例テスト） |

テスト 15（`scripts/restart_check.sh`）の結果は **OK** です。ログは `outputs/restart_check.log` にあります。

1. showdown を再起動 → healthy → healthcheck、結合テストの一部（3 件）、10 試合：すべて成功
2. agent を再起動 → 同上：すべて成功
3. 1,500 試合（並列 4）の実行中に showdown を再起動 → 実行は止まらずに終了し、1,500 試合すべてを記録。
   正常終了 1,496、失敗 4（再起動時に進行中だった対戦。エラーはすべて `timeout after 20s`）。
   失敗したペアは作り直され、残りの対戦は継続しました。
4. その後の再実行：すべて成功

## 6. 対戦結果（ランダム vs ランダム、固定選出）

選出は A が Dragonite / Gengar / Toxapex、B が Metagross / Rotom-Wash / Corviknight です。

| run_id | 試合 | 正常終了 | A 勝 | B 勝 | 引分 | 不正行動 | 平均ターン | 平均対戦時間 | メガシンカ |
|---|---|---|---|---|---|---|---|---|---|
| `battle-20261212T054201Z-28f7`（`--count 1 --save-replays`） | 1 | 1 | 0 | 1 | 0 | 0 | 63 | 87.4 ms | あり |
| `battle-20261212T054201Z-938e`（`--count 100`） | 100 | 100 | 15 | 85 | 0 | 0 | 34.68 | 47.8 ms | 100 試合中 100（A は 96 試合、B は 88 試合） |

100 試合版の内訳：判断記録 7,534 件（`action_count` の合計と一致）、強制交代 398 回、任意交代 1,220 回。
勝率の偏り（B 85%）はランダム方策とこの固定選出の組み合わせによる結果で、Phase 0 の評価対象ではありません。

## 7. ベンチマーク結果

条件：`scripts/benchmark_matrix.sh 1000 1,2,4,8,16`（`outputs/benchmarks/matrix-20261212T053914Z/`）。
各並列数で 1,000 試合、per-battle timeout は 120 秒、プロトコルログと判断記録の保存はオフ
（`battles.jsonl` は保存）、Showdown の simulator サブプロセス数は 4 です。
ホストは i9-14900KF で、WSL2 から見える論理 CPU は 32、メモリは 62 GiB です（WSL の割り当て）。

| 並列数 | 正常 | 異常 | 不正行動 | 平均ターン | 平均対戦時間 (ms) | 平均行動選択時間 (ms) | 対戦/秒 | ターン/秒 | ホスト CPU% 平均/最大 | showdown CPU% 平均/最大 | agent CPU% 平均/最大 | showdown メモリ最大 (MiB) | agent RSS 最大 (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1000 | 0 | 0 | 37.39 | 49.8 | 0.0307 | 19.67 | 735.5 | 4.5/5.3 | 83.9/101.0 | 46.3/81.6 | 1805 | 76 |
| 2 | 1000 | 0 | 0 | 37.36 | 54.4 | 0.0292 | 35.89 | 1341.1 | 7.7/8.9 | 151.2/166.1 | 75.9/81.6 | 1848 | 79 |
| 4 | 1000 | 0 | 0 | 37.40 | 72.6 | 0.0304 | 53.05 | 1984.0 | 10.0/11.4 | 200.8/236.0 | 96.2/97.9 | 1891 | 81 |
| 8 | 1000 | 0 | 0 | 37.70 | 143.7 | 0.0307 | 52.89 | 1993.7 | 10.3/11.4 | 204.8/216.4 | 99.7/100.1 | 1955 | 86 |
| 16 | 1000 | 0 | 0 | 37.21 | 299.0 | 0.0351 | 50.02 | 1861.2 | 10.2/11.6 | 214.5/261.4 | 99.9/100.3 | 2020 | 96 |

- 指標の定義
  - 平均対戦時間：challenge の送信から `|win|` を受信するまで（両プレイヤーの処理を含む）。
  - 平均行動選択時間：agent 側で 1 回の判断にかかる時間（合法手の列挙、観測の構築、方策）。通信時間は含みません。
  - ホスト CPU%：agent コンテナ内の psutil で測った値（/proc/stat は名前空間化されないため、ホスト全体の 32 論理 CPU に対する割合）。
  - コンテナ別の CPU% とメモリ：ホストの `docker stats` を約 1〜2 秒間隔で取った値（100% = 1 コア）。
- 考察（実測からわかること）
  - スループットは並列数 4 で約 53 対戦/秒に達し、その先は伸びません。
  - 並列数 4 以上では agent プロセスの CPU が約 100%（1 コア）に張り付きます。
    Showdown 側は約 2 コアしか使っていません。ボトルネックは単一プロセスの Python agent です。
  - 並列数を上げると平均対戦時間は延び（待ち行列の効果）、対戦/秒はほぼ一定になります。
- 性能目標の数値は事前に設定していません。上記は実測値の記録です。

## 8. Champions 対応の検証（Phase 0C）

`verify-champions` の結果は 15 項目すべて合格です（`outputs/verification/champions_verification.json`）。
各項目は、Showdown の `champions` mod、`gen9`（SV）mod、poke-env 同梱データ、互換レイヤー適用後の poke-env、ライブサーバーの間で実データを比較しています。

| 確認項目 | 実データ |
|---|---|
| フォーマット | `gen9championsbssregmd`、mod は `champions`、singles、pickedTeamSize 3、minTeamSize 6、adjustLevel 50 |
| champions モジュールの使用 | 対戦は `champions` mod で処理される（`Dex.formats` の mod、`|tier|`）。Champions ではテラスタルなし（`canTerastallize → null`）、PP の式は `(pp/5+1)*4` |
| ポケモンデータ | 合法な種族は 437（pokedex 全 1,518 エントリ中）。そのうち 148 は SV では isNonstandard（例：dragonitemega） |
| 能力ポイント | 合計の上限（evLimit）66、1 能力あたり 32 まで、個体値は 31 固定。パック形式では EV 欄に入る（`2,32,,,,32`）。33 を指定すると「more than 32 Stat Points」で拒否される |
| 技 | SV と差がある技が 137。例：Tackle の PP 35 → 20、Rock Slide の命中 90 → 95、Dragon Hammer の威力 90 → 100 |
| 持ち物 | 合法なもの 178（SV は 249）。メガストーン 85 種は Champions でのみ合法 |
| 特性 | 322 件を読み込み。Heatran-Mega は Water Compaction（poke-env 同梱データでは Flash Fire / Flame Body） |
| 覚える技 | Toxapex は SV では Scald を覚えるが、Champions では覚えない |
| メガシンカ | 合法なメガフォルムは 83。Dragoninite → Dragonite-Mega、Metagrossite → Metagross-Mega。Champions 固有のメガ（Meganium、Dragonite、Garchomp-Mega-Z など）を含む |
| SV との区別 | 同じパーティが `gen9ou` では「Dragonite-Mega does not exist in Gen 9」で拒否される |
| poke-env が Champions データを使っているか | 同梱データ（SV）は tackle.pp = 35。互換レイヤー適用後は 20、rockslide.accuracy は 95、heatranmega の特性は Champions の値 |

## 9. 発見した互換性問題と対応

| # | 問題 | 影響 | 対応 |
|---|---|---|---|
| 1 | poke-env 0.17.0 には Champions のデータがなく、`GenData.from_format` が format ID の 4 文字目で世代を決めるため、`gen9champions*` に SV データを使う | 技・種族・特性の値が Champions と異なる | `ChampionsGenData`（`GenData` のサブクラス。静的ファイルの読み込み元だけを Showdown の export に変える）をプロセス全体の gen 9 として登録。poke-env 本体は改変しない |
| 2 | `Player.random_teampreview` は VGC 以外では 6 体すべてを送り、6 体すべてを `_selected_in_teampreview = True` にする（サーバー側が先頭 3 体に切り詰めるので、送信内容とクライアントの状態がずれる） | 選出状態の誤り | `teampreview` をオーバーライドし、`maxChosenTeamSize` 体だけを方策で選んで、その 3 体だけを選出済みにする |
| 3 | poke-env は `[Invalid choice]` を受けると、一定確率（`DEFAULT_CHOICE_CHANCE`）で `/choose default` を送る。つまりサーバーの自動選択に頼る | 不正行動が隠れる | `DEFAULT_CHOICE_CHANCE = 0` にし、`|error|` を種別ごとに数えて記録する（実測では 0 件） |
| 4 | poke-env の `Move.max_pp` は SV の PP アップの式（`pp*8//5`）。Champions は `(pp/5+1)*4`（例：りゅうのまい 32 と 20） | poke-env の PP 追跡が Champions と異なる | 観測の PP はサーバーのリクエスト（`pp` / `maxpp`）を使う。poke-env 側の値は使わない |
| 5 | poke-env はメガシンカ後も `species` を元の種族名のまま保つ。さらに `-mega` の処理では `<species>mega` の種族データを適用するので、Champions のメガZ（`garchompmegaz` など）では `detailschange` で得たフォルムが通常メガのデータで上書きされる（コードから確認、実戦では未発生。採用パーティにメガZはいない） | 相手のフォルムを誤る | 観測はプロトコルの `switch`/`detailschange`/`-mega` から公開フォルムとメガシンカ済みかを追跡する（`details`、`is_mega`） |
| 6 | 能力ポイントはパック形式の EV 欄に入り、poke-env の実数値計算（EV の式）とは意味が異なる | poke-env が計算する実数値は不正確 | 自分の実数値はリクエストの `stats` を使う |
| 7 | `Pokemon(gen, species=...)` を直接作ると `possible_abilities` で AttributeError になる（poke-env の初期化漏れ） | 検証コードのみ | 使わない（pokedex を直接参照する） |
| 8 | Showdown の `validate-team` CLI は optionalDependency の source-map-support を必要とする | `npm ci --omit=optional` では CLI 検証ができない | package-lock と同じバージョン（0.5.21）だけを追加インストール |
| 9 | このフォーマットは `bestOfDefault: true` | Bo3 になる可能性があった | `/challenge user, gen9championsbssregmd` では Bo1 の `battle-…` ルームになることを確認（`>game` ルームは発生しない） |
| 10 | Rotom-Wash の ident は `p2: Rotom`（種族名と異なる） | 種族名で突き合わせると誤判定する | 出場の判定は ident で行う（`selected_idents_*` と `active_participants_*`） |
| 11 | poke-env は listener を停止するときに CancelledError を CRITICAL で出力する | ログのノイズ | 正常な切断の前にプレイヤーのロガーを抑止する |

## 10. 再現性の制約（乱数）

- `--seed` が制御するのは Python 側の方策の乱数だけです。対戦ごとに `"<seed>:<index>:<a|b>"` で再シードします。
  同じリクエスト列に対しては同じ選択をすることをユニットテストで確認しています。
- Showdown のバトル乱数は、サーバーが対戦ごとに `PRNG.generateSeed()`（SodiumRNG、暗号論的乱数）で生成し、
  通常の challenge では指定できません。input log（シードを含む）の出力 `/exportinputlog` には
  スタッフ権限（+ % @ ~）と対戦者の承認が、`/editbattle reseed` には管理者権限が必要です。
  Phase 0 ではどちらも使っていません。
- そのため、同じシードで再実行しても対戦の展開や勝敗は再現しません。乱数まで含めて再現するには、
  サーバーを経由せずに `BattleStream` へ `>start {"formatid": …, "seed": …}` を渡す方法か、
  ローカルサーバーの権限設定が必要です（Phase 1 への引き継ぎ事項）。

## 11. 未解決事項

- 実際の対戦での引き分けは未観測です（集計が残っている 5,101 試合、つまりベンチマーク 5,000 試合と battle 101 試合で 0 件）。引き分けの集計はユニットテスト（`summarize`）と
  poke-env の `tied()` の経路でのみ確認しています。
- `maybeTrapped` で交代が拒否される経路（`[Unavailable choice]`）と、さいきのいのりの経路は、
  採用パーティでは発生しないため、ユニットテストでのみ確認しています。
- 接続断の検知はタイムアウト頼みです。Showdown が再起動すると、進行中の対戦は per-battle timeout
  （既定 300 秒、テストでは 20 秒）が来るまで待ちます。
- スループットは単一プロセスの agent で頭打ちになります（約 53 対戦/秒）。
- 公式ゲームとの仕様差は、Showdown の実装を正としたため独自には調べていません（Showdown のデータとルールの範囲で記録）。
  VGC Timer のルールはありますが、タイマーは開始していません（`start_timer_on_battle_start=False`）。
- poke-env 内部の Battle 状態（PP、実数値、メガZ のフォルム）は、§9 の 4〜6 のとおり Champions と完全には一致しません。
  観測は影響を受けない設計にしていますが、poke-env の状態を直接使う機能を作るときは注意が必要です。

## 12. Phase 1 への引き継ぎ事項

1. **学習データ**：`decisions.jsonl` は、観測（プレイヤーが観測できる情報のみ）、合法手、選択した行動、
   `protocol_index`、`request_kind` を、`(run_id, battle_id)` で `battles.jsonl` と結べます。
   教師あり学習用の変換は Phase 1 で作ります。ベンチマークは記録をオフにして測っているので、
   記録をオンにしたときの性能は別途測る必要があります。
2. **方策の追加**：`decision_ai.agents.base.Policy` を継承し、`select_team` と `choose` を実装します。
   通信、合法性の確認、記録は battle 層が担当します。選出の最適化は Phase 0 の範囲外なので、固定選出のままです。
3. **乱数の再現性**：§10。評価で再現性が必要になったら、BattleStream を直接使うか、ローカルサーバーの権限設定を検討します。
4. **スループット**：並列数 4 以上で agent の 1 コアが飽和します。より多く回すには、agent を
   複数プロセスに分ける（ワーカーごとに別プロセス）か、Showdown の simulator サブプロセス数を
   調整して測り直します（`SHOWDOWN_SIMULATOR_PROCESSES`）。
5. **互換性**：§9 の 4〜6（PP の式、メガZ、能力ポイントの実数値）は、poke-env の状態を使う機能
   （ダメージ計算など）を作る前に対応方針を決めます。poke-env の上流で Champions に対応する動きがあれば、それも確認します。
6. **Showdown の更新**：SHA を上げるときは、`verify-champions`、全テスト、`restart_check.sh`、
   ベンチマークを再実行し、本書と同じ形式で記録します。

## 13. 実行方法

[docs/setup.md](../setup.md) を参照してください。主なコマンドは次のとおりです。

```bash
docker compose build && docker compose up -d
docker compose exec agent python -m decision_ai.cli healthcheck
docker compose exec agent python -m decision_ai.cli validate-teams
docker compose exec agent python -m decision_ai.cli verify-champions
docker compose exec agent python -m decision_ai.cli battle --count 100
docker compose exec agent python -m decision_ai.cli benchmark --count 1000 --concurrency 4
docker compose exec agent pytest tests/unit tests/integration
scripts/restart_check.sh
scripts/benchmark_matrix.sh 1000 1,2,4,8,16
```
