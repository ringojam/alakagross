# Phase 1：ベースライン AI と学習データ基盤

作成日：2026-12-12。ブランチ `phase-1`（Phase 0 のコミット `4f8296b` から派生）。
すべての数値は `outputs/`（git 管理外）にある実行結果から転記しています。括弧内は `run_id`、`evaluation_id`、またはファイルです。

## 1. 完了状況

| 完了条件 | 結果 |
|---|---|
| 1A〜1H の機能 | 実装済み（§2） |
| Phase 0 のテストがすべて通る | 通過。Phase 0 の 54 件（単体 42、結合 12）はすべて残っており、削除や条件の緩和はしていない。`test_observation.py` は観測 v2 の許可リストに更新した（§4） |
| 新規テストが通る | 単体 97 件、結合 12 件を追加。全 163 件が通過（`outputs/phase1/full_tests.txt`）、ruff check と format もエラーなし |
| 明らかな不正行動 0 | 評価の 21,000 戦とその他の実行のすべてで `[Invalid choice]` は 0 件 |
| 予期しない異常終了なし | 評価の 21,000 戦で失敗 0（完走率 1.0） |
| サーバー拒否の特殊ケースを分けて記録 | Mega Gengar（かげふみ）の隠れた拘束による `[Unavailable choice]` を 675 件記録（eval-rr-cdef-20261212）。不正行動とは別に数え、拒否の後に再判断できている（§9） |
| 異種 AI 間 10,000 戦以上、自己対戦、複数チームの評価 | 異種 AI 間 14,000 戦（team_a:team_b で 10,000、追加チームで 4,000）、自己対戦 7,000 戦、計 21,000 戦（§10〜§12） |
| 判断ログを有効にした状態の速度 | 測定済み（§13） |
| TypeAware と Tactical が Random を上回る | 達成。Random を除く相手に対するスコアは Random 0.229、TypeAware 0.782、Tactical 0.830（team_a:team_b）。追加チームでは 0.246、0.696、0.901（§10、§11） |
| 有効な判断レコード 10 万件以上、分割間で試合の重複なし、非公開情報なし、条件と方策を追跡できる | 733,806 件、重複 0、許可リスト検査とキー検査で違反 0、manifest に run_id、方策設定のハッシュ、チームのハッシュを記録（§14、§15） |

Phase 2 以降の機能（確率推論、探索、学習）は実装していません。


## 2. 実装した機能

| 項目 | 内容 |
|---|---|
| 1A Catalog | `champions/catalog.py`：種族（フォルム、タイプ、種族値、特性、メガ形態、必要道具、合法性）、技（タイプ、分類、威力、命中、PP、Champions の最大 PP、優先度、対象、追加効果、フラグ、関数実装のキー）、道具（メガストーン対応、きのみ）、特性、フォーマット情報、覚える技。初期化時に一括読み込み（約 0.1 秒）、未知 ID は `UnknownEntryError`、SV へのフォールバックなし |
| 1A タイプ相性 | `champions/type_effectiveness.py`：champions mod の typechart。複合タイプは積。特性（ふゆう、ちょすい等）と道具（ふうせん）の無効化は `mechanics.py` に分離 |
| 1A 技の分類 | `champions/mechanics.py`：固定ダメージ、連続技、威力変動、一撃必殺、溜め・反動で動けない技、交代技、反動技、条件付き技、積み技、回復技、状態異常技、設置技、壁、まもる、天候、フィールド、その他。対応済み／近似／未対応を付与（§7） |
| 1B 観測 v2 | `battle/observation.py`（`OBSERVATION_VERSION = 2`）。自分側は HP 実数・最大 HP・現在タイプ・実数値・ランク・状態・技と PP・持ち物・特性・メガ可否・揮発状態・拘束、相手側は公開情報のみ（§4） |
| 1B サーバー拒否 | `[Unavailable choice]`（隠れた拘束、`maybeTrapped`）を受けた判断を `server_rejected` として記録し、更新後のリクエストで再判断。不正行動（`[Invalid choice]`）とは別に数える |
| 1C 方策 | `attack_random`、`max_power`、`type_aware`（§5）。`random` は維持 |
| 1D 方策 | `tactical`：説明可能なスコア合算型（§5、§6） |
| 1E チーム | 6 チーム（既存 2＋新規 4）。`teams.toml` にスタイル・目的・固定選出・ハッシュ。すべて Showdown の Team Validator で合法（§8） |
| 1E CLI | `battle --team-a/--team-b/--policy-a/--policy-b/--select-a/--select-b/--explain/--tactical-config`。既定（random vs random、team_a vs team_b、選出 1,2,3）は Phase 0 と同じ |
| 1F 評価 | `evaluate`：チーム入れ替え×挑戦側入れ替え×自己対戦の総当たり、勝敗・スコア・Wilson 95% 区間・完走率・不正行動・サーバー拒否・ターン数・判断時間（平均と P50/P95/P99）・交代・メガ率・行動種別頻度・チーム別・選出別・失敗理由、Bradley-Terry レーティング、`outputs/evaluations/<evaluation_id>/` へ 7 ファイル出力 |
| 1G データセット | `dataset build/validate`：1 判断 1 行、入力とラベルの分離、プレイヤー視点の結果、異常レコードの隔離、試合単位／チーム組み合わせ単位の分割、manifest、複数 run の統合、Phase 0 ログ（観測 v1）の取り込み |

## 3. 追加・変更したモジュール

| モジュール | 種別 | 内容 |
|---|---|---|
| `ids.py` | 新規 | Showdown と同じ ID 正規化（`showdown/client.py` から移動） |
| `champions/catalog.py`, `type_effectiveness.py`, `mechanics.py` | 新規 | 1A |
| `battle/observation.py` | 変更 | 観測 v2、`PublicTracker`（公開フォルム、メガ、タイプ変化、最後の技、特性の公開、自分の交代ターン） |
| `battle/state_view.py` | 新規 | 観測＋合法手＋Catalog の読み取り専用ビュー |
| `battle/player.py` | 変更 | `PublicTracker` の利用、サーバー拒否の記録、`policy_info` の記録 |
| `recording/records.py` | 変更 | `DecisionRecord.server_rejected / rejection / policy_info`、`BattleRecord.sides`（サイド別統計） |
| `agents/base.py` | 変更 | `Policy.explain / last_info / config()` |
| `agents/rule_based.py`, `scoring.py`, `attack_random.py`, `max_power.py`, `type_aware.py`, `tactical.py`, `registry.py` | 新規 | 1C/1D |
| `teams.py` | 変更 | `teams.toml` の読み込みとハッシュ照合、名前またはパスでのチーム指定、固定選出の解決 |
| `runner.py` | 変更 | サイド別統計、方策設定とハッシュの記録、終了時の未完了タスクの取り消し |
| `evaluation/{matchup,tournament,metrics,rating,report}.py` | 新規 | 1F |
| `datasets/{schema,builder,validation,splitting}.py` | 新規 | 1G |
| `cli.py` | 変更 | `evaluate`、`dataset build/validate`、battle のオプション追加 |
| `docker/showdown/export_data.js` | 変更 | `callbacks.json`（技・道具・特性の関数実装のキー）を追加出力。Showdown のコミットは変更なし |
| `configs/policies/tactical.toml` | 新規 | TacticalPolicy の係数 |
| `teams/champions/reg_md/team_{c,d,e,f}.txt`, `teams.toml` | 新規 | 1E |

Policy は通信をせず、評価モジュールは戦闘処理を持たず（`runner.run_battles` を呼ぶだけ）、
データセット生成は元のログを読むだけです。依存ライブラリ、Showdown のコミット、poke-env は更新していません
（TOML の読み込みは標準ライブラリの `tomllib`）。

## 4. 観測スキーマの変更（v1 → v2）

`OBSERVATION_VERSION = 2`。値の出どころは 3 種類に分け、キー名で区別します。

- 公開（revealed）：プロトコルで示された値（`revealed_moves`、`revealed_item`、`revealed_ability`、HP 割合、状態など）
- ルールから導出（derived）：公開情報とゲームデータから一意に決まる値（`derived_types`：公開フォルムのタイプ、またはプロトコルのタイプ変化、`derived_ability`：そのフォルムの特性が 1 つだけの場合、`unrevealed_slots`：選出数 − 登場済み数）
- 推定（assumed）：観測には入れません。方策の仮定は方策の設定（`tactical.toml` の `[assumptions]`）と `policy_info` に記録します

| 区分 | 追加・変更したキー |
|---|---|
| `self.party[]` | `species`、`hp`、`max_hp`（瀕死時は以前のリクエストの値）、`hp_fraction`、`status`、`fainted`、`types`（Catalog のフォルムのタイプ、タイプ変化を反映） |
| `self.active` | `moves[]` を `{id, pp, maxpp, disabled, target}` に、`can_mega_evo`、`trapped`、`maybe_trapped`、`boosts`、`volatiles`、`is_mega`、`last_move` |
| `self` | `bench_available`、`fainted_count`、`side_conditions`（`{name: {layers, started_turn, turns_left}}`）、`switch_turns`（自分が瀕死以外で交代したターン。プロトコル由来） |
| `opponent.revealed[]` | `volatiles`（場に出ている間）、`derived_types`、`derived_ability`、`last_move`。`revealed_ability` はプロトコルで特性が示された場合のみ（poke-env が特性 1 つの種族に自動で入れる値は `derived_ability` 側）。`revealed_item` は `-mega` で示されたメガストーンも含む |
| `opponent` | `unrevealed_slots`、`fainted_count`、構造化した `side_conditions` |
| `field` | `weather`・`fields` を `{name: {started_turn, turns_left}}` に、`trick_room` |

- 残りターン数は観測できないので `turns_left: null` です（未知を未知として保持）。
- 禁止項目（相手のチーム定義、未使用の技、能力ポイント、性格、相手宛てのリクエスト、`debug`）は入れていません。
  単体テストの許可リスト検査と、実戦ログ全件の再検証（§9）で確認しています。
- 互換性：Phase 0 の記録（v1）は書き換えず、データセット化では v1 のまま取り込みます（欠けている v2 のキーは補完しません）。
- Phase 0 の単体テスト `test_observation.py` は、相手側の許可リストと版番号の検査を v2 のキー集合に更新しました。
  検査を緩めたのではなく、v2 で追加したキーを許可リストに明示的に加え、公開済み情報の検査（使用済みの技・判明した持ち物と特性）はそのまま残しています。

## 5. AI アルゴリズム

共通（`agents/rule_based.py`）：固定選出（選出の最適化はしない）、`legal_actions` の要素だけを返す（返す前に確認）、
同点はシード付き乱数で決める（観測・合法手・シードが同じなら同じ行動）、通信・ファイル書き込みなし、内部状態なし。
メガシンカの規則は `always`（最初の機会にメガシンカ。技の評価ではメガ形態のタイプで一致判定し、実数値はリクエストの値のまま）
と `never` を明示的に選びます。既定はすべて `always`、`random` だけは合法手（メガあり・なし両方を含む）から一様です。

| 方策 | 通常ターン | 強制交代 | 備考 |
|---|---|---|---|
| `random` | 合法手から一様 | 一様 | Phase 0 のまま |
| `attack_random` | 攻撃技（Catalog の分類が物理・特殊）から一様。攻撃技がなければ技から一様、技もなければ合法手から一様 | 一様 | 自発的な交代はしない |
| `max_power` | 威力×命中率（必中は 1.0、連続技は期待回数、溜め技は半分）を最大値で割って 0〜1 に正規化し、最大を選ぶ。威力を決められない攻撃技（威力変動、一撃必殺、damageCallback）は固定の代替威力 60 を使い、`policy_info.unevaluable` に記録。変化技は 0。全部 0 なら技から一様 | 一様 | タイプ相性は見ない |
| `type_aware` | 期待ダメージ割合（威力、命中、タイプ一致、タイプ相性、判明・導出した特性と道具による無効、自分の実数値とランク、相手は公開フォルムの種族値から固定仮定で近似した実数値とランク、平均乱数）を相手の残り HP で頭打ちにして最大を選ぶ。交代：各ポケモンの対面評価（攻撃＝持ち技の最大期待ダメージ割合、防御＝相手の公開済み攻撃技、または公開タイプの威力 80 の一致技という固定の脅威）で、控えの最良が現在より `switch_margin`（0.3）以上よく、かつ最良の技より高いときに交代 | 対面評価が最良の控え | 正確なダメージ計算ではない |
| `tactical` | §6 のスコア合算 | 交代評価（交代コストなし）＋生存 | 係数は設定ファイル |

## 6. TacticalPolicy の係数

`score = attack + knockout + survival + setup + recovery + status + field + switch + mega − risk_penalty`。
すべて「ポケモン 1 体の最大 HP に対する割合」を単位にそろえ、係数は
[`configs/policies/tactical.toml`](../../configs/policies/tactical.toml) にあります（設定のハッシュは run_meta と `policy_info` に記録）。

| 成分 | 計算 | 係数（既定） |
|---|---|---|
| attack | 期待ダメージ割合 ×（先に倒されるなら 0） | `attack = 1.0` |
| knockout | 平均乱数のダメージが相手の残り HP 以上なら 1 × 命中率（ヒューリスティック） | `knockout = 0.6` |
| survival | このターンに倒れるなら −1（先に相手を倒せる場合と、まもるの場合を除く）。交代では、交代先が受ける一撃＋設置技のダメージで判定 | `survival = 0.5` |
| setup | 有効な積み（物理技があれば攻撃、特殊技があれば特攻、遅ければ素早さ、脅威の分類に応じて防御・特防）の段数。上限 `setup_max_stage = 2` を超える分は 0。脅威が `setup_safe_threat = 0.45` 以上なら 0。余地がなければ無駄行動ペナルティ | `setup = 0.25`／段 |
| recovery | 実際に回復できる割合。減っている HP が `recovery_min_missing = 0.25` 未満なら無駄行動ペナルティ | `recovery = 1.0` |
| status | 状態異常の価値 × 命中率 × 相手の HP 割合。既に状態異常・タイプや特性で無効なら無駄行動ペナルティ | `status = 0.35`、`[status_value]` |
| field | 設置技：層の価値 × 相手の残り交代回数（上限の層数なら無駄行動ペナルティ）。壁：脅威の分類と一致し未設置なら脅威 × 2（上限 1）、設置済みならペナルティ。まもる：小さな正の値、連続ならペナルティ | `hazard = 0.12`、`screen = 0.2`、`protect = 0.05` |
| switch | 交代先の対面評価 − 現在の対面評価 − 設置技のダメージ − 固定の交代コスト − 直近 2 ターンの自分の交代回数 × 連続交代ペナルティ − 失う正のランク × 係数 − 交代先の状態異常 | `switch = 1.0`、`switch_cost = 0.15`、`recent_switch = 0.25`、`lost_boost = 0.1`、`bench_status = 0.1` |
| mega | メガシンカ版の行動への定数（規則で選ぶので順位は変えない。記録用） | `mega = 0.0` |
| risk_penalty | 命中しない分のダメージ（(1 − 命中) × ダメージ割合）＋反動（与えたダメージから換算） | `risk = 0.5` |
| useless | 無駄な補助技（上限の設置、状態異常の重ねがけ、満タン近くの回復など）。合法手からは除外しない | `useless = 0.5`、`protect_repeat = 0.5` |

相手の未知の値の固定仮定（`[assumptions]`）：能力ポイントは全能力 0、ただし素早さは 32（悲観的に速いと仮定）、性格補正なし、
威力を決められない技は 60、技が未公開の相手の脅威は各公開タイプの威力 80 の物理・特殊技、種族不明の相手は種族値 80。
行動順は優先度、次に実効素早さ（ランク、まひ）で決め、トリックルームでは逆にします。
相手の実際の型は参照しません。履歴は観測に含まれる自分の交代ターンと最後に使った技だけです。
利得行列や混合戦略は使いません。

## 7. 対応済み・近似・未対応のメカニクス

Catalog の合法技 525 個の分類（`classify_move`、Showdown の関数実装のキーも判定に使用）：

| 種別 | 対応済み | 近似 | 未対応 |
|---|---|---|---|
| 通常の攻撃技 | 217 | 16（威力・タイプを変える関数あり） | |
| 固定ダメージ | 2（レベル依存・定数） | | 7（damageCallback） |
| 連続技 | 4（回数固定） | 8（2〜5 回は期待 3.1 回、命中判定ごとの技） | |
| 威力変動（basePowerCallback、威力 0） | | | 32 |
| 一撃必殺 | | | 4 |
| 溜め・反動で動けない技 | | 17（威力を半分として扱う） | |
| 条件付きの攻撃（onTry 等で失敗しうる） | | 19 | |
| 交代技（とんぼがえり等） | 3 | | |
| 反動技 | | 13 | |
| 積み技 | 18 | 5（関数実装あり） | |
| 回復技 | 5 | 6（天候依存などの関数実装。回復量 1/2 と仮定） | |
| 状態異常技 | 11 | | |
| 設置技 | 4 | | |
| 壁 | 2 | 1（オーロラベール） | |
| まもる系 | | 6 | |
| 天候・フィールド・その他の場 | | | 14 |
| その他の変化技 | | | 111 |
| 合計 | 266 | 91 | 168 |

- 未対応の技は 0 威力の攻撃として扱わず、方策側で明示的に代替値（max_power、type_aware）または「効果を評価しない」（tactical の注記）にします。
- タイプ相性と、特性（ふゆう、もらいび、ちょすい、よびみず、かんそうはだ、ちくでん、ひらいしん、でんきエンジン、そうしょく、どしょく、こんがりボディ）・道具（ふうせん）による無効化は分けて扱います。特性・道具は判明または導出した場合だけ使います。
- 変化技は、Showdown と同じく `ignoreImmunity: false` の技（でんじは等）だけタイプ無効の影響を受けます。
- 未対応（ダメージ計算に入れていないもの）：特性・道具による威力や実数値の補正、天候、フィールド、急所、乱数幅、壁の軽減、能力ランク以外の揮発状態、交代先の読み、相手の行動の予測。

## 8. チーム一覧

`teams/champions/reg_md/teams.toml` に、スタイル、目的、固定選出、ハッシュ（空白を正規化したファイルの SHA-256）を記録しています。
ハッシュが一致しない場合は読み込みを拒否します。6 チームとも `validate-teams` で合法と判定されました（`outputs/phase1/validate_teams.json`）。
作成時に Champions の覚える技と道具条項で 3 か所が不合格になり、差し替えました（ガオガエンのはたきおとす→DDラリアット、
ドヒドイデのねっとう→なみのり、同じ道具の重複）。

| チーム | スタイル | 構成（固定選出は先頭 3 体、先頭が先発） | SHA-256（先頭 12 桁） |
|---|---|---|---|
| team_a | 積み | Dragonite@Dragoninite、Gengar@Focus Sash、Toxapex@Leftovers、Klefki@Light Clay、Garchomp@Choice Scarf、Sylveon@Choice Specs | 7a1fb3460c27 |
| team_b | 起点作り | Metagross@Metagrossite、Rotom-Wash@Sitrus Berry、Corviknight@Leftovers、Glimmora@Focus Sash、Hippowdon@Rocky Helmet、Kingambit@Black Glasses | d4b82035ec39 |
| team_c | バランス | Scizor@Scizorite、Milotic@Leftovers、Gholdengo@Choice Specs、Excadrill@Focus Sash、Incineroar@Sitrus Berry、Clefable@Life Orb | 2a0dffc30b2e |
| team_d | 対面 | Gengar@Gengarite、Lucario@Focus Sash、Weavile@Choice Band、Hydreigon@Choice Specs、Talonflame@Life Orb、Tyranitar@Choice Scarf | 8044e498cf19 |
| team_e | サイクル | Slowbro@Leftovers、Rotom-Heat@Choice Scarf、Gliscor@Toxic Orb、Primarina@Assault Vest、Cinderace@Life Orb、Mamoswine@Choice Band | 238b0dd4c0a7 |
| team_f | 受け | Garganacl@Leftovers、Skarmory@Rocky Helmet、Umbreon@Colbur Berry、Toxapex@Shuca Berry、Snorlax@Lum Berry、Clefable@Sitrus Berry | 43785bbc2d4e |

team_d は Mega Gengar を先発させるため、相手のリクエストに `maybeTrapped`（隠れた拘束）が出ます。サーバー拒否の経路を実戦で確認する用途も兼ねています。

## 9. テスト結果

`docker compose exec -T agent python -m pytest tests -p no:logging -q -rA`：**163 passed**（`outputs/phase1/full_tests.txt`）。
Phase 1 着手前のベースラインは 54 passed（`outputs/phase1/baseline_tests.txt`）で、その 54 件はすべて現在も通過しています。

| ファイル | 件数 | 主な内容 |
|---|---|---|
| `unit/test_catalog.py` | 39 | 取得、未知 ID、非標準の扱い、ID 正規化、単タイプ・複合タイプ・無効、特性無効とタイプ相性の分離、状態異常の無効、メガ形態（メガZ を含む）、技の分類、特殊技を 0 威力扱いしない、命中率の正規化、Phase 0 の回帰（たいあたりの PP、いわなだれの命中、ドラゴンハンマーの威力、Heatran-Mega の特性、メガ一覧、Toxapex の覚える技）、Catalog と元データの全件一致、PP と実数値の式、関数実装の回復技・積み技の扱い |
| `unit/test_observation.py` | 6 | Phase 0 のテスト（許可リストは v2 に更新） |
| `unit/test_observation_v2.py` | 13 | リクエスト由来の自分側、フォルムのタイプ、判明と導出の区別、`-mega` のメガストーン、未公開数、最後の技、タイプ変化、特性の帰属、場の層数、交代ターン |
| `unit/test_policies.py` | 26 | 合法手のみ、シードによる再現性、同点処理、入力以外を参照しないこと、AttackRandom の攻撃優先と代替、MaxPower の期待威力と評価不能技の代替、メガ規則、タイプ相性、TypeAware の交代、強制交代、Tactical の回復・積み・設置技・状態異常・交代と連続交代の抑止・設置技のダメージ・まもるの連続・説明の合計、拘束時、未知の技 |
| `unit/test_evaluation.py` | 8 | チーム・挑戦側の入れ替え、X 視点への変換（X が b 側のとき、引き分け、失敗）、Wilson 区間、W/L/D、パーセンタイル、Bradley-Terry、勝敗行列とレポート 7 ファイル、自己対戦のサイド別集計 |
| `unit/test_datasets.py` | 11 | プレイヤー視点の結果、ラベルと合法手の整合、異常レコードの隔離（理由別）、入力に非公開情報や事後情報がないこと、改ざんの検出、試合単位の分割、チーム組み合わせ単位の分割、Phase 0（観測 v1）の取り込み、出力先の上書き拒否、元ログを変更しないこと |
| `integration/test_phase1.py` | 12 | 5 方策それぞれの実戦、強制交代、全 6 チームの実戦、状態異常・設置技と観測・プロトコルの整合（HP 割合、状態異常、場の状態と層数）、補助技の使用、`maybeTrapped` の拒否と再判断（意図的に発生）、並列、総当たり評価、評価結果からのデータセット生成と検証 |

結合テストの作成中に見つけた問題：Showdown は `-damage` の HP に色の記号を付けることがある（例 `20/100y`）。
テスト側の解析を直しました（観測は poke-env の解析を使うので影響なし）。また、状態異常や設置技の発生を偶然に任せないよう、
テスト用の方策（状態異常技・設置技を優先）を使っています。

## 10. 総当たりの勝敗行列（team_a:team_b）

`evaluate --policies random,attack_random,max_power,type_aware,tactical --team-pairs team_a:team_b --count-per-assignment 250 --concurrency 4 --seed 1`
（eval-rr-ab-20261212、run 60 個）。ペアごとに 4 通りの割り当て（X が team_a／team_b × 挑戦側／被挑戦側）を 250 戦ずつ、計 1,000 戦。
自己対戦を含む 15 ペア、15,000 戦、失敗 0、不正行動 0、サーバー拒否 0、所要時間 475.6 秒。

行の方策の列の方策に対するスコア（引き分けは 0.5、各セル n = 1,000。対角は自己対戦で X 側のスコア）：

| | random | attack_random | max_power | type_aware | tactical |
|---|---|---|---|---|---|
| **random** | 0.500 | 0.279 | 0.460 | 0.088 | 0.088 |
| **attack_random** | 0.721 | 0.497 | 0.586 | 0.147 | 0.128 |
| **max_power** | 0.540 | 0.414 | 0.500 | 0.061 | 0.043 |
| **type_aware** | 0.912 | 0.853 | 0.939 | 0.484 | 0.423 |
| **tactical** | 0.912 | 0.872 | 0.957 | 0.577 | 0.503 |

自分以外に対する成績（4,000 戦ずつ）：

| 方策 | W | L | D | スコア | 95% CI（Wilson） | 平均ターン | 判断時間 ms 平均 / P50 / P95 / P99 | 自発交代／戦 | 強制交代／戦 | メガ率 |
|---|---|---|---|---|---|---|---|---|---|---|
| tactical | 3318 | 682 | 0 | 0.830 | [0.818, 0.841] | 15.2 | 0.380 / 0.320 / 0.550 / 0.923 | 0.65 | 1.12 | 1.00 |
| type_aware | 3127 | 873 | 0 | 0.782 | [0.769, 0.794] | 14.1 | 0.253 / 0.201 / 0.356 / 0.628 | 0.19 | 1.33 | 1.00 |
| attack_random | 1582 | 2418 | 0 | 0.396 | [0.381, 0.411] | 24.7 | 0.110 / 0.084 / 0.145 / 0.226 | 0 | 1.84 | 1.00 |
| max_power | 1058 | 2942 | 0 | 0.265 | [0.251, 0.278] | 24.6 | 0.123 / 0.089 / 0.153 / 0.249 | 0 | 1.88 | 1.00 |
| random | 915 | 3085 | 0 | 0.229 | [0.216, 0.242] | 23.5 | 0.054 / 0.043 / 0.070 / 0.120 | 3.36 | 2.26 | 0.80 |

行動種別の頻度（選出を含む全判断に対する割合）：tactical は技 0.782、メガシンカ付きの技 0.058、自発交代 0.038、強制交代 0.065。
type_aware は技 0.786、メガ 0.061、自発交代 0.011、強制交代 0.081。random は技 0.723、メガ 0.030、自発交代 0.125、強制交代 0.084。

自己対戦（各方策 1,000 戦）：挑戦側のスコアは 0.491〜0.518 で、どの方策でも 95% 区間が 0.5 を含みます（挑戦側による偏りは検出されませんでした）。
一方、チームの差は大きく、team_a 側のスコアは random 0.154、attack_random 0.175、max_power 0.002、type_aware 0.230、tactical 0.149 でした。

考察：
- 研究目標（TypeAware と Tactical が Random を上回る）は、両方のチーム割り当てで達成しました。両方とも 95% 区間は重なりません。
  Tactical は TypeAware に対して 0.577（n = 1,000）です。
- MaxPower は AttackRandom より弱い結果でした（0.414）。タイプ相性を見ないので、効果のない技（例：ひこうタイプやふゆうへのじしん）や命中の低い大技を選び続けるためと考えられます。
  評価用のベースラインとして、意図どおりの実装（威力×命中のみ）のまま残しています。
- team_b が team_a に大きく有利で、方策の差よりチームの差が大きくなる組み合わせがあります（例：max_power の自己対戦で team_a は 0.002）。
  このため評価は必ずチームを入れ替え、チーム別の成績も併記しています。

## 11. レーティング

Bradley-Terry（MM 法、引き分けは半勝、事前分布として仮想の引き分け 0.5 戦）を、Random を 0 とする Elo 型の尺度で表しました。
自己対戦は除いています。この評価の中だけで比較できる値で、人間のレーティングとは対応しません。勝敗行列（§10、§12）と合わせて読みます。

| 方策 | team_a:team_b（eval-rr-ab-20261212） | team_c:team_d ＋ team_e:team_f（eval-rr-cdef-20261212） |
|---|---|---|
| tactical | 480.1 | 548.4 |
| type_aware | 435.6 | 345.2 |
| attack_random | 129.3 | 104.3 |
| max_power | 28.9 | 21.1 |
| random | 0.0 | 0.0 |

## 12. チーム別の成績（追加チーム）

`evaluate ... --team-pairs team_c:team_d,team_e:team_f --count-per-assignment 50 --concurrency 4 --seed 2`（eval-rr-cdef-20261212、run 120 個）。
15 ペア × 2 組 × 4 割り当て × 50 戦 = 6,000 戦、失敗 0、不正行動 0、サーバー拒否 675 件（random 422、type_aware 10、tactical 7、
残りは自己対戦。すべて Mega Gengar の拘束による交代の拒否）、所要時間 193.1 秒。

自分以外に対する成績（1,600 戦ずつ）：tactical 0.901 [0.886, 0.915]、type_aware 0.696 [0.673, 0.718]、attack_random 0.384 [0.360, 0.408]、
max_power 0.273 [0.252, 0.296]、random 0.246 [0.226, 0.268]。

方策×チームのスコア（各 400 戦、自分以外に対して）：

| 方策 | team_c | team_d | team_e | team_f |
|---|---|---|---|---|
| tactical | 0.980 | 0.730 | 1.000 | 0.895 |
| type_aware | 0.928 | 0.705 | 0.770 | 0.380 |
| attack_random | 0.533 | 0.193 | 0.603 | 0.208 |
| max_power | 0.428 | 0.203 | 0.345 | 0.118 |
| random | 0.253 | 0.050 | 0.658 | 0.025 |

team_a:team_b の方策×チーム（各 2,000 戦）：tactical 0.696 / 0.964、type_aware 0.638 / 0.926、attack_random 0.173 / 0.618、
max_power 0.033 / 0.497、random 0.020 / 0.438（team_a / team_b）。選出は全チームで固定（1,2,3）なので、選出別の成績はチーム別と同じです。

TypeAware は受けチーム（team_f）で 0.380 と弱くなります。回復・状態異常・設置技を評価しないためで、Tactical（0.895）との差が最も大きいチームです。

## 13. ベンチマーク（判断ログ有効）

`benchmark --count 1000 --concurrency 1,4,8 --save-decisions --save-protocol`（team_a vs team_b、`outputs/phase1/bench_logging.log`）。
agent のプロセスだけを測っています（psutil）。

| 方策 | 並列数 | 成功 | 対戦/秒 | ターン/秒 | 判断時間 平均 ms | agent CPU 平均 % | agent RSS MB | run_id |
|---|---|---|---|---|---|---|---|---|
| random vs random | 1 | 1000 | 12.70 | 475.5 | 0.065 | 60.9 | 111 | bench-c1-20261212T135621Z-6a22 |
| random vs random | 4 | 1000 | 21.92 | 824.4 | 0.064 | 97.9 | 111 | bench-c4-20261212T135740Z-d898 |
| random vs random | 8 | 1000 | 22.24 | 823.0 | 0.065 | 99.6 | 111 | bench-c8-20261212T135826Z-aee4 |
| tactical vs tactical | 1 | 1000 | 23.75 | 326.8 | 0.313 | 67.1 | 109 | bench-c1-20261212T135912Z-e064 |
| tactical vs tactical | 4 | 1000 | 36.86 | 511.3 | 0.313 | 99.3 | 109 | bench-c4-20261212T135954Z-716f |
| tactical vs tactical | 8 | 1000 | 36.39 | 503.2 | 0.328 | 99.9 | 110 | bench-c8-20261212T140021Z-736a |

- 不正行動と失敗はすべて 0 件です。並列数 4 以上で agent の 1 コアが飽和します（Phase 0 と同じ傾向）。
- Phase 0 のログなし（random vs random、並列数 4）は 53.05 対戦/秒、1,984.0 ターン/秒でした（matrix-20261212T053914Z）。
  判断ログ・プロトコル保存と観測 v2 を有効にした状態は 21.92 対戦/秒、824.4 ターン/秒で、ログなしの約 4 割です。
  ログ有無と観測の版の両方が変わっているため、両者の寄与は分けて測っていません。Tactical 同士は試合が短い（平均約 14 ターン）ため、対戦/秒は random 同士より高くなります。
- 評価の実行（判断ログ有効、プロトコル保存なし、並列数 4）は 31.6 対戦/秒（eval-rr-ab-20261212）と 31.1 対戦/秒（eval-rr-cdef-20261212）でした。

## 14. データセットの件数

**本データセット**：`dataset build`、eval-rr-ab-20261212 の run 60 個、試合単位の分割、シード 0（`outputs/datasets/rr-ab-battle-split`、3.0 GB）。

| 分割 | 行（判断） | 試合 |
|---|---|---|
| train | 587,240 | 11,968 |
| val | 74,455 | 1,539 |
| test | 72,111 | 1,493 |
| 合計 | 733,806 | 15,000 |

- 方策別：random 184,956、attack_random 173,828、max_power 183,102、type_aware 95,551、tactical 96,369。
  リクエスト別：通常 681,898、強制交代 51,908。選出の判断 30,000 件は行にしていません（固定選出で方策の判断ではないため。manifest に件数を記録）。
- 隔離 0 件（この評価では失敗、不正行動、サーバー拒否が 0 件だったため）。
- 観測はすべて v2 です。

**統合・チーム分割データセット**：Phase 0 の run（battle-20261212T054201Z-938e、観測 v1）、team_d vs team_e の run（battle-20261212T134010Z-98bd）、
eval-rr-cdef-20261212 の run 120 個を統合し、チーム組み合わせ単位で分割（`outputs/datasets/mixed-team-split`）。
行は train 273,570、val 1,863、test 7,334、隔離 738 件（すべて `server_rejected`）。観測 v1 が 7,334 件、v2 が 275,433 件です。
v1 の観測は補完せずそのまま取り込みました。チームの組み合わせは 4 組しかないので、分割の比率は 80/10/10 から大きくずれます
（組み合わせ単位では train 2 組、val 1 組、test 1 組）。

## 15. 分割の検証

`dataset validate`（`outputs/phase1/dataset_validate_rr_ab.json`、`outputs/phase1/dataset_validate_mixed.json`）：

| 検査 | 本データセット | 統合・チーム分割 |
|---|---|---|
| スキーマ・ラベル（`legal_actions[index] == selected_action`、結果と値の整合）の違反行 | 0 | 0 |
| 入力内の禁止キー（debug、policy_info、request、winner など）と相手側の許可リスト外のキー | 0 | 0 |
| 判断キーの重複 | 0 | 0 |
| 複数の分割に現れる試合 | 0 | 0 |
| 複数の分割に現れるチーム組み合わせ | （試合単位の分割） | 0 |
| manifest の行数とファイルのハッシュ | 一致 | 一致 |

入力は `input.observation` と `input.legal_actions` だけで、ラベル（選択行動、結果）は `label` に分けています。
観測は判断時点までのプロトコルとリクエストから作られたもので、`protocol_index` で生ログと照合できます。

## 16. 未解決事項

- ダメージの推定は平均乱数の近似で、特性・道具による補正、天候、フィールド、急所、壁、交代先の読みは入れていません（§7）。
  相手の実数値は固定の仮定（能力ポイント 0、素早さだけ 32、性格補正なし）です。
- メガシンカ後の自分の実数値は、メガシンカしたターンの判断ではリクエストの値（進化前）のままです（タイプだけメガ形態を使います）。
- 関数で回復量を決める技（ねむる、つきのひかり等）は回復量 1/2 と仮定しています。ねむる（全回復）は過小評価です。
- 評価はチームの差に強く影響されます（§10、§12）。6 チームは手作業で作ったもので、環境の代表ではありません。
- 引き分けは今回も実戦で観測されませんでした（評価の 21,000 戦で 0 件）。さいきのいのりの経路も、採用チームにないため単体テストのみです。
- 判断ログを有効にすると速度は Phase 0（ログなし）の約 4 割（ターン/秒）になり、agent の 1 コアで頭打ちになります。
- チーム組み合わせ単位の分割は、組み合わせが少ないと比率が目標から大きくずれます（manifest に実際の件数を記録）。
- サーバーに拒否された判断（`server_rejected`）はデータセットでは隔離しています（実行されなかった行動のため）。
- eval-rr-ab-20261212 の実行中に、技の分類（関数実装の回復技・積み技を「近似」とし、つきのひかり等を回復技として扱う）を修正しました。
  team_a と team_b にはこの修正で行動が変わる技がないため、結果はそのまま有効です（はねやすめの分類は回復技のままで、回復量も同じ）。
  eval-rr-cdef-20261212、ベンチマーク、データセット、テストは修正後のコードで実行しています。
- 自己対戦の集計は当初、同じ方策の両サイドを合算しており常に 0.5 になっていました。チーム別・挑戦側別に直し、
  両評価のレポートを `evaluate --report-only` で `matches.jsonl` から作り直しました（対戦は再実行していません）。

### 発見した互換性問題（Phase 0 の §9 に追加）

| # | 問題 | 対応 |
|---|---|---|
| 12 | poke-env の `stop_listening` は受信処理のタスク（`PSClient._active_tasks`）を取り消さないので、run の終了後に "Task was destroyed but it is pending" が出る | `PlayerPair.close` で残ったタスクを取り消して待つ（poke-env 本体は改変しない） |
| 13 | poke-env は特性が 1 つしかない種族の `ability` を自動で埋める（プロトコルで公開されていなくても） | 観測では、プロトコルで示された特性だけを `revealed_ability` とし、種族データから決まる特性は `derived_ability` に分ける |
| 14 | poke-env は `-mega` で示されたメガストーンを相手の持ち物として記録しない | `PublicTracker` で `-mega` のメガストーンを記録し、`revealed_item` に使う |
| 15 | `maybeTrapped`（Phase 0 では単体テストのみ）は実戦で発生し、交代は `[Unavailable choice] Can't switch: The active Pokémon is trapped` で拒否され、続いて `trapped: true` のリクエストが来る | 拒否された判断に `server_rejected` と理由を付け、再判断は別のレコードにする。不正行動の数には含めない |
| 16 | Showdown は HP 表示に色の記号を付けることがある（`20/100y`） | 観測は poke-env の解析を使うので影響なし。テストの解析を修正 |

## 17. Phase 2 への引き継ぎ事項

1. **観測**：観測 v2 は「判明」と「導出」をキーで分けています。Phase 2 の確率推論（相手の持ち物、技、能力ポイント、選出の推定）は、
   推定値を観測に入れず、別の構造（信念状態）として持つ前提で設計してください。`unrevealed_slots`、`preview_species`、
   `revealed_moves`、`revealed_item`、`derived_ability` が推定の入力になります。
2. **固定仮定の置き換え**：`agents/scoring.Assumptions`（相手の能力ポイント、素早さ、脅威の威力）は、推論結果で置き換えられる場所です。
   Tactical の係数と仮定は `tactical.toml` にあり、ハッシュが run_meta とデータセットに残ります。
3. **データセット**：733,806 件（試合単位の分割）と統合版があり、ラベルは方策の行動（最適行動ではない）と 1 試合の結果（勝率ではない）です。
   相手の行動予測の学習に使う場合は、相手側の判断も同じ形式で入っていることを利用できます（`player` が a/b）。
4. **評価**：`evaluate` はペア、チーム入れ替え、挑戦側入れ替えを自動で行い、run_id との対応を残します。新しい方策は
   `agents/registry.py` に登録すれば総当たりに入ります。チームの差が大きいので、比較は同じ割り当てで行ってください。
5. **速度**：判断ログ有効で約 22〜37 対戦/秒（並列数 4）。大規模な自己対戦には agent の複数プロセス化が必要です。
6. **ダメージ計算**：完全な計算エンジンは Phase 1 の範囲外です。必要になったら、Showdown の BattleStream をシミュレータとして使うか、
   独自実装かを Phase 3 の探索と合わせて決めてください。

## 18. 実行方法

[docs/setup.md](../setup.md) を参照してください。Phase 1 で追加した主なコマンド：

```bash
docker compose exec agent python -m decision_ai.cli validate-teams
docker compose exec agent python -m decision_ai.cli battle --policy-a tactical --policy-b random --count 1000 --concurrency 4
docker compose exec agent python -m decision_ai.cli evaluate --policies random,attack_random,max_power,type_aware,tactical \
    --team-pairs team_a:team_b --count-per-assignment 250 --concurrency 4 --seed 1
docker compose exec agent python -m decision_ai.cli dataset build --run-dir outputs/runs/<run_id> --output outputs/datasets/<name>
docker compose exec agent python -m decision_ai.cli dataset validate --input outputs/datasets/<name>
```
