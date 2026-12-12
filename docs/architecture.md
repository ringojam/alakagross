# アーキテクチャ（Phase 1 時点）

## 全体像

```
┌────────────── host (WSL2 Ubuntu 24.04) ──────────────┐
│  docker compose                                      │
│                                                      │
│  ┌──────────── agent (Python 3.11) ───────────┐      │   network "battle"
│  │ cli ── runner ── PlayerPair(A,B)           │      │   (internal: no internet,
│  │                    │                       │ ws://showdown:8000/  no published ports)
│  │          ChampionsPlayer (poke-env Player) ├──────┼──► showdown (Node 22, pinned SHA)
│  │            │  request → legal actions      │      │      gen9championsbssregmd
│  │            │  battle  → observation        │      │      champions mod
│  │            ▼                               │      │
│  │          Policy (agents/*)  ← 通信しない    │      │
│  │            │  StateView + Catalog          │      │
│  │          RunWriter → outputs/runs/<run_id> │      │
│  │                                            │      │
│  │ evaluation ── runner を呼ぶだけ             │      │
│  │   → outputs/evaluations/<evaluation_id>    │      │
│  │ datasets ── runs を読むだけ（書き換えない）  │      │
│  └────────────────────────────────────────────┘      │
│      ▲ /opt/showdown-export (Showdown 由来のデータ表)  │
└──────────────────────────────────────────────────────┘
```

- **Showdown が正**です。対戦処理、乱数、合法性の判定（チーム検証と選択の受理）はすべてサーバー側で行います。
- `showdown` イメージのビルド時に `export_data.js` が `champions` と `gen9` の両 mod の
  データ表（pokedex, moves, items, abilities, typechart, learnsets, formats-data）を
  JSON に書き出します。agent イメージは Compose の `additional_contexts` でこれを
  `/opt/showdown-export` にコピーします。両者は同じ SHA から生成されるので、データのずれは起きません。
  Phase 1 からは、関数で実装された効果（`onBasePower` など）のキー一覧 `callbacks.json` も書き出し、
  静的データだけでは評価できない技を `Catalog` / `mechanics` で判別します。

## モジュール（`src/decision_ai`）

| モジュール | 責務 |
|---|---|
| `config.py` | 環境変数の読み込みと接続先の安全性検査（公開サーバー、コンテナ内 localhost、wss の拒否）、Champions 以外のフォーマットの拒否 |
| `showdown/client.py` | 生の WebSocket クライアント。ハンドシェイク、`|formats|` の解析、ゲストログイン、`/utm` と `/vtm` によるサーバー側チーム検証 |
| `champions/data.py` | **互換レイヤー**。poke-env の gen9 `GenData` を Champions データに差し替える（サブクラスで、読み込み元だけを変更） |
| `champions/verify.py` | Phase 0C の検証。Champions、SV、poke-env 同梱データ、poke-env の現用データ、ライブサーバーを比較する |
| `champions/catalog.py` | Champions データ参照基盤（種族・技・道具・特性・フォーマット・覚える技）。初期化時に一括読み込み、未知 ID は例外、SV へのフォールバックなし |
| `champions/type_effectiveness.py` | champions mod のタイプ相性表。複合タイプは積。特性・道具の無効化とは分離 |
| `champions/mechanics.py` | 技の分類（固定ダメージ、連続技、威力変動、一撃必殺、溜め技など）と対応状況（対応済み・近似・未対応）、能力ランク倍率、Champions の実数値式、平均乱数のダメージ近似 |
| `ids.py` | Showdown と同じ ID 正規化（`toID`） |
| `battle/state_view.py` | 観測＋合法手＋Catalog から作る読み取り専用のビュー（方策の入力の整形のみ） |
| `agents/rule_based.py` | ルールベース方策の共通処理（固定選出、メガシンカ規則、合法性の確認、同点処理） |
| `agents/scoring.py` | 方策が共有する評価関数（命中率、タイプ相性、相手実数値の固定仮定、期待ダメージ割合、脅威、対面評価） |
| `agents/attack_random.py`, `max_power.py`, `type_aware.py`, `tactical.py` | ベースライン AI（Phase 1C/1D） |
| `agents/registry.py` | 方策名 → 生成関数、方策設定のハッシュ |
| `evaluation/*` | 対戦割り当て（チーム・挑戦側の入れ替え）、総当たり、指標、Bradley-Terry レーティング、レポート |
| `datasets/*` | 判断ログ → 1 判断 1 行のデータセット（スキーマ、生成、検証、分割） |
| `teams.py` | 固定パーティの読み込み、ハッシュ、パック形式への変換、`teams.toml`（スタイル・目的・固定選出・ハッシュ）の読み込み |
| `battle/actions.py` | `|request|` JSON から合法手を列挙する（インデックス指定の `/choose`、`/team`）。リクエスト種別（選出、通常、強制交代、さいきのいのり、待機）を区別する |
| `battle/observation.py` | 判断時点の観測を作る。自分側はリクエスト由来、相手側は公開情報の許可リスト方式 |
| `battle/player.py` | `ChampionsPlayer`。poke-env Player のサブクラスで、通信、プロトコルの記録、選出、行動送信、不正行動の計数を担当する。判断は Policy に委譲する |
| `agents/base.py` | `Policy` インターフェース（`select_team`、`choose`）と `FixedSelectionMixin` |
| `agents/random_agent.py` | 合法手から一様に選ぶランダム方策（選出は固定） |
| `runner.py` | 並列実行（K ワーカー × プレイヤーペア）、タイムアウト、プレイヤーの再生成、結果レコードの作成と集計 |
| `recording/records.py` | `BattleRecord`、`DecisionRecord`、JSONL の書き込み |
| `resources.py` | psutil による CPU とメモリのサンプリング |
| `cli.py` | `healthcheck`、`validate-teams`、`verify-champions`、`battle`、`benchmark`、`evaluate`、`dataset build/validate` |

## 対戦処理と意思決定の分離

- `Policy` は `DecisionContext(battle_id, turn, kind, observation, legal_actions)` を受け取り、
  `legal_actions` の要素を 1 つ返します。通信や poke-env の内部状態には触れません。
- `ChampionsPlayer` は返された行動が合法手に含まれることを送信前に確認します。
  含まれない場合はその行動を送らずに投了し、`error` に記録します。
- 選出（`TeamPreviewContext`）、通常行動（`MOVE`）、強制交代（`FORCE_SWITCH`）は
  リクエスト種別で区別し、記録にも `request_kind` として残します。

## 方策（Phase 1）

- すべての方策は `DecisionContext` だけを入力とし、`legal_actions` の要素を返します。
  ルールベース方策は内部状態を持たず、観測・合法手・乱数シードが同じなら同じ行動を返します
  （同点はシード付き乱数で決めます）。履歴が必要な場合も、観測に含まれる公開情報
  （自分の交代ターン、最後に使った技）だけを使います。
- 方策は Catalog を引数で受け取ります。ファイルの読み込みは registry で 1 回だけ行い、方策自身は通信もファイル書き込みもしません。
- 説明（スコア内訳）は `Policy.last_info` に置き、battle 層が `--explain` 指定時に
  `DecisionRecord.policy_info` として記録します。観測やデータセットの入力には入りません。

## 評価とデータセット

- `evaluation` は対戦処理を持ちません。割り当てごとに `runner.run_battles` を呼び、
  その `BattleRecord`（Phase 1 でサイド別統計 `sides` を追加）を評価用レコードに変換します。
- `datasets` は `outputs/runs/` を読むだけで、元のログは変更しません。入力（観測・合法手）と
  ラベル（選択行動・結果）をスキーマ上で分け、異常レコードは理由付きで隔離します。

## 観測と非公開情報

- 自分側：サーバーのリクエスト（自分宛て）にある情報を使います（技の PP、実数値、持ち物、特性）。
  poke-env 側の PP や実数値の計算は Champions とずれるため使いません（phase_00.md 参照）。
- 相手側：poke-env の Battle（受信プロトコルだけから作られる）から、許可リストの項目だけを取り出します。
  対象は種族、公開フォルム、HP 割合、状態異常、能力変化、使用済みの技、判明した持ち物と特性、メガシンカの有無です。
  Phase 1（観測 v2）では、公開フォルムから決まるタイプ（`derived_types`）、特性が 1 つしかない場合の
  特性（`derived_ability`）、揮発状態、最後に使った技、未公開の選出数、場の状態（層数）を追加しました。
  「判明（revealed）」と「ルールから導出（derived）」は別のキーにし、推定値は観測に入れません。
  相手のチーム定義、能力ポイント、性格、未使用の技、相手宛てのリクエストは参照しません。
- `DecisionRecord.protocol_index` は、その判断の時点で受信していたプロトコルの行数です。
  観測と生ログを後から突き合わせて検証できます（テスト 16 はこれを使っています）。

## 並列実行とタイムアウト

- 並列数が K のとき、K 組の `PlayerPair` を作ります。各組は自分の試合を順番に実行します。
- 1 試合ごとに `asyncio.wait_for` で時間を区切ります。タイムアウトや例外が起きた場合は、
  未終了の対戦に両者が `/forfeit` を送ってからペアを破棄し、新しいユーザー名で作り直します。
  Showdown の再起動で接続が切れた場合も、この経路で復旧します。
- poke-env はすべて同じイベントループで動かします（Player に `loop=` を渡します）。
