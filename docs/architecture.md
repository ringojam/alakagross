# アーキテクチャ（Phase 0 時点）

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
│  │            │                               │      │
│  │          RunWriter → outputs/runs/<run_id> │      │
│  └────────────────────────────────────────────┘      │
│      ▲ /opt/showdown-export (Showdown 由来のデータ表)  │
└──────────────────────────────────────────────────────┘
```

- **Showdown が正**です。対戦処理、乱数、合法性の判定（チーム検証と選択の受理）はすべてサーバー側で行います。
- `showdown` イメージのビルド時に `export_data.js` が `champions` と `gen9` の両 mod の
  データ表（pokedex, moves, items, abilities, typechart, learnsets, formats-data）を
  JSON に書き出します。agent イメージは Compose の `additional_contexts` でこれを
  `/opt/showdown-export` にコピーします。両者は同じ SHA から生成されるので、データのずれは起きません。

## モジュール（`src/decision_ai`）

| モジュール | 責務 |
|---|---|
| `config.py` | 環境変数の読み込みと接続先の安全性検査（公開サーバー、コンテナ内 localhost、wss の拒否）、Champions 以外のフォーマットの拒否 |
| `showdown/client.py` | 生の WebSocket クライアント。ハンドシェイク、`|formats|` の解析、ゲストログイン、`/utm` と `/vtm` によるサーバー側チーム検証 |
| `champions/data.py` | **互換レイヤー**。poke-env の gen9 `GenData` を Champions データに差し替える（サブクラスで、読み込み元だけを変更） |
| `champions/verify.py` | Phase 0C の検証。Champions、SV、poke-env 同梱データ、poke-env の現用データ、ライブサーバーを比較する |
| `teams.py` | 固定パーティの読み込み、ハッシュ、パック形式への変換 |
| `battle/actions.py` | `|request|` JSON から合法手を列挙する（インデックス指定の `/choose`、`/team`）。リクエスト種別（選出、通常、強制交代、さいきのいのり、待機）を区別する |
| `battle/observation.py` | 判断時点の観測を作る。自分側はリクエスト由来、相手側は公開情報の許可リスト方式 |
| `battle/player.py` | `ChampionsPlayer`。poke-env Player のサブクラスで、通信、プロトコルの記録、選出、行動送信、不正行動の計数を担当する。判断は Policy に委譲する |
| `agents/base.py` | `Policy` インターフェース（`select_team`、`choose`）と `FixedSelectionMixin` |
| `agents/random_agent.py` | 合法手から一様に選ぶランダム方策（選出は固定） |
| `runner.py` | 並列実行（K ワーカー × プレイヤーペア）、タイムアウト、プレイヤーの再生成、結果レコードの作成と集計 |
| `recording/records.py` | `BattleRecord`、`DecisionRecord`、JSONL の書き込み |
| `resources.py` | psutil による CPU とメモリのサンプリング |
| `cli.py` | `healthcheck`、`validate-teams`、`verify-champions`、`battle`、`benchmark` |

## 対戦処理と意思決定の分離

- `Policy` は `DecisionContext(battle_id, turn, kind, observation, legal_actions)` を受け取り、
  `legal_actions` の要素を 1 つ返します。通信や poke-env の内部状態には触れません。
- `ChampionsPlayer` は返された行動が合法手に含まれることを送信前に確認します。
  含まれない場合はその行動を送らずに投了し、`error` に記録します。
- 選出（`TeamPreviewContext`）、通常行動（`MOVE`）、強制交代（`FORCE_SWITCH`）は
  リクエスト種別で区別し、記録にも `request_kind` として残します。

## 観測と非公開情報

- 自分側：サーバーのリクエスト（自分宛て）にある情報を使います（技の PP、実数値、持ち物、特性）。
  poke-env 側の PP や実数値の計算は Champions とずれるため使いません（phase_00.md 参照）。
- 相手側：poke-env の Battle（受信プロトコルだけから作られる）から、許可リストの項目だけを取り出します。
  対象は種族、公開フォルム、HP 割合、状態異常、能力変化、使用済みの技、判明した持ち物と特性、メガシンカの有無です。
  相手のチーム定義、能力ポイント、性格、未使用の技、相手宛てのリクエストは参照しません。
- `DecisionRecord.protocol_index` は、その判断の時点で受信していたプロトコルの行数です。
  観測と生ログを後から突き合わせて検証できます（テスト 16 はこれを使っています）。

## 並列実行とタイムアウト

- 並列数が K のとき、K 組の `PlayerPair` を作ります。各組は自分の試合を順番に実行します。
- 1 試合ごとに `asyncio.wait_for` で時間を区切ります。タイムアウトや例外が起きた場合は、
  未終了の対戦に両者が `/forfeit` を送ってからペアを破棄し、新しいユーザー名で作り直します。
  Showdown の再起動で接続が切れた場合も、この経路で復旧します。
- poke-env はすべて同じイベントループで動かします（Player に `loop=` を渡します）。
