@AGENTS.md

## Claude Code 向けの補足

- ホストの OS は WSL2 Ubuntu 24.04 です。Python のコマンドはすべて `docker compose exec -T agent ...` で実行します。
- 対戦やベンチマークの出力は `outputs/`（git 管理外）に置かれます。
  フェーズ記録に結果を書くときは、`outputs/` にある実行結果から転記し、`run_id` も併記します。
- `scripts/restart_check.sh` と `scripts/benchmark_matrix.sh` は Docker を操作するので、ホスト側で実行します。
