# AGENTS.md — alakagross 開発ガイド（AI エージェント・開発者向け）

## プロジェクト

- 名称は alakagross です。旧名称 decision_intelligence_platform は使いません。
- 対象は Pokémon Champions の `gen9championsbssregmd`（BSS Reg M-D、シングル、6 体から 3 体選出、レベル 50）です。
- 現在のフェーズは [docs/phases/phase_00.md](docs/phases/phase_00.md) を参照してください。
  フェーズの範囲外の機能は実装しません。

## 環境

- Python 3.11 は Docker（`agent` サービス）内でのみ使います。ホストの Python は使いません。
- コマンドは `docker compose exec agent ...` で実行します。
  - テスト：`pytest tests/unit`、`pytest tests/integration`（showdown の稼働が必要）
  - Lint：`ruff check src tests`、`ruff format --check src tests`
- 依存関係は uv で管理します（`pyproject.toml` は完全固定、`uv.lock` はコミット対象）。
  追加するときは `uv add <pkg>==<ver>` を使い、lock も更新します。
- Showdown のコミット SHA は `compose.yaml` と `docker/showdown/Dockerfile` で固定しています。
  変更するときは、フォーマットの存在、`verify-champions`、全テストを再確認します。

## 守ること

- Showdown を戦闘処理の正とします。合法手は必ずサーバーの `|request|` から作り
  （`decision_ai.battle.actions`）、不正な行動を送ってサーバー側の補正に頼る設計にはしません。
- Champions 固有の仕様を SV の仕様で代用しません。SV への自動フォールバックは禁止です。
- 対戦処理（`decision_ai.battle`、`runner`）と意思決定（`decision_ai.agents`）を分けます。
  Policy は通信をせず、`DecisionContext` を受け取って合法手の 1 つを返すだけにします。
- 観測（`decision_ai.battle.observation`）には、プレイヤーが観測できる情報だけを入れます。
  相手の非公開情報を入れないでください。デバッグ用の完全状態は `DecisionRecord.debug` に分けて置き、方策の入力にはしません。
- poke-env 本体は改変しません。互換性の問題はサブクラスやオーバーライドで最小限に吸収し、
  `docs/phases/phase_00.md` の「互換性問題」に記録します。
- 特定のポケモンや技に依存する場当たり的な実装をしません。
- テストを通すために仕様を緩めません。実行していないテストを成功として扱いません。
  実行結果は捏造せず、実測値を記録します。
- 公開 Showdown サーバーへの接続や認証はしません（`config.check_ws_url` で拒否されます）。
- 将来の予定だけを理由にした空モジュールや過剰な抽象化を作りません。
