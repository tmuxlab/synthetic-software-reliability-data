# synthetic-software-reliability-data

ソフトウェア信頼性予測(Transformer 等による故障数予測)の評価用に作成した、**多次元擬似データの生成スクリプトと生成済みデータセット**です。

ソフトウェア信頼性成長モデル(GO モデル)の期待故障数を土台に、テスト工数・環境要因・変更量・未解決バグ数などの共変量が故障数に影響する状況を模擬しています。故障数は負の二項分布(過分散を表現可能)で生成します。

## 構成

```
.
├── synth_reliability_generator.py   # データ生成スクリプト
└── data/
    ├── {name}.csv                   # 時系列データ(1行 = 1日)
    └── {name}.meta.json             # 生成パラメータ・シード・リリース日
```

## データセット

6種類(短期3・長期3)を用意しています。

| 名前 | 期間 | 特徴 |
|---|---|---|
| `S1_simple_growth` | 21日 | 基本形。過分散が弱く(k=30)、変更の影響なし |
| `S2_overdispersed` | 21日 | 強い過分散(k=6)、環境スパイクが多い、変更由来のバグ混入あり |
| `S3_release_shift` | 21日 | リリースの影響が大きい(変更量・未解決バグ・重大度が急増) |
| `L1_tailing_growth` | 90日 | 終盤に故障が収束しにくい「裾の長い」成長 |
| `L2_change_injection` | 90日 | 変更に起因するバグ混入が強く、変更バーストが多い |
| `L3_env_seasonal` | 90日 | 環境要因の週周期・ノイズ・スパイクが強い |

※ 日数 120 日以下を短期(リリース間隔 約3〜4週)、それ超を長期(約1〜1.5か月)として生成しています。

## 変数

| 列名 | 内容 |
|---|---|
| `day` | 日(1始まり) |
| `test_effort` | テスト工数(平日>休日、リリース前後で増加) |
| `coverage` | テストカバレッジ(飽和曲線、リリース時に低下) |
| `changes` | その日の変更数 |
| `open_bugs` | 未解決バグ数(状態変数) |
| `severity_mix` | 重大度の比率(時間とともに減少、リリース時に上昇) |
| `environment` | 環境要因(0〜1、週周期+ノイズ+スパイク) |
| `release_flag` | リリース日なら 1 |
| `software_faults` | **目的変数**:その日の発見故障数 |
| `cumulative_faults` | 累積故障数 |

## 使い方

### データを読む

```python
import pandas as pd
df = pd.read_csv("data/S1_simple_growth.csv")
```

### データを再生成する

```bash
pip install numpy pandas
python synth_reliability_generator.py
```

`synth_reliability_out/` に CSV・メタ JSON・zip が出力されます。シードは各データセットごとに固定(`1000 + i*17`)です。

> 注意: `data/` 内のファイルと、現行スクリプトの出力が完全一致するかは未確認です。`meta.json` の `created_at` は生成時刻のため毎回変わります。

## 生成の仕組み(概要)

1. リリース日をランダムに決定し、テスト工数・環境・カバレッジの時系列を生成
2. 各日の期待故障数 μ を以下で計算
   - GO モデルの増分 `a(e^{-b(t-1)} - e^{-bt})`
   - × softplus(工数・環境・遅れ付き変更量・未解決バグ・カバレッジ・リリースの線形結合)
   - + 変更由来のバグ混入 `inject_coef × changes(t-lag) × severity_mix`
3. 負の二項分布(Gamma-Poisson 混合)から故障数をサンプリング
4. 故障数・工数に基づいて未解決バグ数を更新(次の日の変更量にフィードバック)

パラメータの詳細は `synth_reliability_generator.py` の各 `profile` と、`data/*.meta.json` を参照してください。

## 備考

本データは**完全な人工データ**であり、実プロジェクトのデータは含みません。
