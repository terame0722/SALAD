# SALAD の論理異常合成実験

## 処理経路

既存の SAM・擬似ラベル・セグメンテーション学習はそのまま利用できる。配布マップを使う場合は生成不要。
`salad_dataset.py` の ImageFolderWithoutTargetWithSeg が RGB と同じ順のインデックス PNG を read_mask で float32 の 6×256×256 one-hot にする。
正常 seg のコピーとランダムな訓練マップ diff_seg（同一画像もあり得る）を次の関数に渡す。
返値は順に識別 mask、反転前の除外領域、合成後 anom_seg。前二者は 256×256 float32。

|既存関数|合成と教師|
|---|---|
|create_draem_anomalies|Perlin 領域をランダムなクラスに変更。mask は変更画素、除外領域は元々そのクラスだった領域との積。|
|change_label_same_img|同一画像の成分を隣接クラスに統合。mask は統合先の連結領域まで含み、除外は元成分。|
|copy_label_diff_img|diff_seg の成分を画像中心で ±90 度の範囲で回転し貼付。両マスクは貼付先の該当クラス全体。|
|copy_and_change|同一画像の変更後に別画像の成分を貼付。各マスクの最大値。|

既存の成分抽出は背景チャネルも含め面積 >200。既存の抽選・正常な合成処理は保持。
例外として候補や隣接クラスが無い場合のエラーを防ぎ、完全に無変化なら全条件で偽陽性教師をゼロにする。
既存の無変化例まで原版とビット一致する保証はない。

新手法は synthesis.py で同じ画像内の成分自体を変形。8近傍、クラス0を背景と仮定。
既定の `--support_mode strict` は面積64画素以上、画像の12%以下、端に非接触、周囲1画素が単一クラスの候補のみ。
元の穴はその周囲クラスで埋める。重心基準の最近傍アフィン変換を使い、移動・交換は整数シフト。
交換は異クラスで共通の下地が必要。はみ出し、他部品との接触・重なり、分裂、
期待面積から15%超のずれ、差分不足は棄却する。成功時の両マスクは実ラベル差分。
Dataset で除外領域を反転したものが recon_mask。失敗時は正常コピー、mask=0、recon_mask=1。
train_salad.py は正常例も連結し、AE の再構成教師は正常 seg 全体、U-Net の教師は mask。
recon_mask は損失で未使用。訓練の集計時だけ第6返値に手法名を追加。検証・評価では合成しない。

### 複数クラスに接する部品の比較

`--support_mode adaptive` を明示すると、面積と端の条件は維持し、他クラスの部品との接触を許す。
背景0と面積上限を超える連結成分を下地と仮定する。周囲1画素に下地があれば候補とし、
空いた画素はその周囲で最も近い下地画素のラベルで埋める。最も多く接する下地クラスを記録し、
移動先ではそのクラスの下地と選択部品が空けた画素だけを使う。交換は同じ主な下地を持つ
異クラスの組に限定する。小さい領域の上書き、同クラスとの結合、前景クラス別の連結成分数の変化を棄却する。
大きい領域が実際に下地である保証はなく、正常RGBとの目視比較が必要。

既存の inspect02 と比較する例。研究室PCで SALAD-lab から実行する。

```bat
python visualize_synthesis.py -c all --anomaly_mode all --new_only --support_mode adaptive --experiment inspect03 --samples 30 --seed 42 --mvtec_loco_path ..\SALAD\data\mvtec_loco --mvtec_loco_seg_path ..\SALAD\data\mvtec_loco_composition_maps
```

同じデータ・seed で同じ正常画像を抽出する。候補数や再試行数が変わるため個々の変形パラメータは一致しない。
`rates.json` の failures は画像ごとの失敗理由（no_part は候補なし、one_class は異クラスなし、
different_support は共通の主な下地なし、rejected_after_selection は選択後に全試行棄却）。
rejected_attempts は成功画像での途中の棄却も含む延べ試行数、excluded_components は候補から除外された成分数。
同じ画像の成分数を4手法で重複加算しない。従来の diagnose_inspect02.py は strict 専用。
学習に採用する場合も同じ --support_mode を指定し、設定ごとに別の --experiment を使う。
合成が成立しない場合は正常例を返すため、成功率0の条件をその手法の効果として解釈しない。

## 抽選設計

全条件でまず従来通り50%で合成を試行。下表は試行内の確率。

|条件|既存1手法あたり|追加1手法あたり|
|---|---:|---:|
|baseline|25%|0%|
|scaling / translation / rotation / swapping|12.5%|指定手法50%|
|all|12.5%|12.5%|
|単独指定 + --new_only|0%|指定手法100%|
|all + --new_only|0%|25%|

--new_probability で追加群の条件付き確率を設定（既定0.5）。一度に採用するのは1手法。
既存4関数からの抽選と処理を毎回残して既存乱数消費をそろえ、新手法採用時はその出力を破棄。
new_only でもこの計算コストがある。追加群の選択と変形には seed と DataLoader ワーカーの
torch.initial_seed() から分岐した独立 NumPy 乱数を使用。失敗時に他方式への振替や追加サンプル生成なし。
同じ環境・ワーカー数・シードで比較する。CUDA の完全な決定性は保証しない。

## 研究室の Windows PC で GitHub・VS Code・Anaconda を使う

Git for Windows、Anaconda、VS Code と Microsoft の Python 拡張機能を使用する。
以下のコマンドは Windows のコマンドプロンプト用。GitHub の認証を求められたら、
研究室PCのブラウザから自分のアカウントでログインする。共有PCでは個人用のOSアカウントを使う。

### 初回のコード取得

Anaconda Prompt で保存先の親フォルダーに移動し、次を実行する。
既存の SALAD フォルダーと区別するため、取得先の名前を SALAD-lab としている。

```bat
git clone --branch experiment/logical-anomaly-synthesis https://github.com/terame0722/SALAD.git SALAD-lab
cd SALAD-lab
git status -sb
conda env list
```

同じリポジトリを既に取得している場合は、既存フォルダーで
`git remote -v` と `git status -sb` を確認する。origin が terame0722/SALAD で
未保存の変更がなければ、`git fetch origin`、`git switch experiment/logical-anomaly-synthesis`、
`git pull --ff-only` の順で切り替えられる。変更がある場合は別の空フォルダーに clone すると干渉しない。

### Python 環境と VS Code

以下は NVIDIA GPU と CUDA 12.1 対応ドライバを想定。既に SALAD 環境があれば
作成を省略し、既存の依存関係を保ちたい場合は別名の環境を作成する。

```bat
conda create -n SALAD python=3.10 pip -y
conda activate SALAD
python -c "import sys; print(sys.executable)"
code .
```

VS Code で Ctrl+Shift+P → **Python: Select Interpreter** を開き、上で表示された
SALAD 環境の python.exe を選ぶ。`code` が見つからない場合は「フォルダーを開く」で
SALAD-lab を開く。ターミナルのプロファイルは **Command Prompt** を選び、
新しい統合ターミナルで以下を実行する。先ほどと同じ python.exe であることを確認してからインストールする。
conda を認識しない場合は Anaconda Prompt で `conda init cmd.exe` を実行して VS Code を再起動する。

```bat
conda activate SALAD
python -c "import sys; print(sys.executable)"
nvidia-smi
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.0 opencv-python==4.10.0.84 imgaug==0.4.0 scikit-learn pandas timm positional-encodings tqdm segment-anything segment-anything-hq gdown
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m unittest -v test_synthesis
```

### 次回以降の更新

実験前に VS Code の統合ターミナルで `git status -sb` を確認する。
実験ブランチにいて変更がなければ `git pull --ff-only` で更新する。
一連の比較には同じコミットを使い、実行中はコードを更新しない。
実験開始前に次のようにバージョンを控えておく。ファイル名は実験ごとに変える。

```bat
if not exist results mkdir results
git rev-parse HEAD > results\study01_commit.txt
python -m pip freeze > results\study01_packages.txt
```

GitHub から同期されるのは Git の追跡対象だけ。データセット、生成モデル、実験結果は
研究室PCの data、results に保存し、研究室の規則に沿って別途バックアップする。

### データの準備

CPU 検証だけなら cu121 を cpu に変更。既存学習には CUDA と初回の Torch Hub 接続
（adeelh/pytorch-multi-class-focal-loss）が必要。信頼できる重みだけをロードする。
[LOCO AD](https://www.mvtec.com/company/research/datasets/mvtec-loco/downloads) を利用条件に従い data\mvtec_loco に展開。
マップ未取得時のみ空の data ディレクトリ内に配布物を取得する例を示す。

```bat
cd data
gdown 1yXdOhHLO47wl7pGYjUudvSRsCz84E-Gc -O mvtec_loco_composition_maps.zip
tar -xf mvtec_loco_composition_maps.zip
cd ..
```

data\mvtec_loco と data\mvtec_loco_composition_maps の両方で
カテゴリ\train\good\000.png などの名前・並びと validation、test の対応を確認。
本比較では data\imagenet\train\クラス名\画像 も用意し、全条件で同じデータを使う。

### 学習前の可視化

```bat
python visualize_synthesis.py -c all --anomaly_mode all --experiment inspect01 --samples 10 --seed 42
python visualize_synthesis.py -c pushpins --anomaly_mode all --new_only --experiment inspect02 --scales 0.6 1.4 --distances 24 48 --angles -90 45 90 --min_area 64 --max_fraction 0.12 --attempts 12 --min_change 0.2
```

results\inspect01\preview\42\カテゴリ に設定、normal_parts.csv、rates.json、
各手法の samples.jsonl と画像別の rgb, normal, anomaly, mask, diff, recon_mask PNG を保存。
訓練正常画像の同一抽出集合に各方式を強制適用。失敗も保存。既存 DRAEM は回転範囲を記録。
成功率は差分あり件数 / 試行件数。実際に論理違反である確率とは異なる。

**事前に条件を固定する方法**
normal_parts.csv は train/good 全件から候補の面積・重心・主軸（180度周期）・異方性を記録。
カテゴリ、クラス、下地、必要なら位置クラスタごとに面積と位置の分布を調べる。
例えば正常の中央98%の範囲を多くの変形例が外れるよう倍率（面積は倍率の二乗）や移動量を選ぶ。
位置が自由な部品や主軸が不安定な円形部品には位置・角度の異常を仮定しない。
--exclude_classes 1 4 などで製品本体や不適切な対象を除外できる。
分布による棄却は自動ではない。--min_change は差分画素数 / 元部品の合計面積の下限で、
正常変動の除外を保証しない。同クラスの接触部品は分離不能。混在した周囲や密集した部品では
成功率が低くなり得る。全条件で共通設定を事前記録し、テスト画像・ラベル・途中評価で調整しない。

### 短時間の疎通、本学習、再評価

```bat
python train_salad.py -c screw_bag --experiment smoke01 --anomaly_mode all --seed 42 -t 10 -i none
python train_salad.py -c screw_bag --experiment only01 --anomaly_mode rotation --new_only --seed 42
for %C in (breakfast_box juice_bottle pushpins screw_bag splicing_connectors) do for %M in (baseline scaling translation rotation swapping all) do python train_salad.py -c %C --experiment study01 --anomaly_mode %M --seed 42
python ablation.py results\study01 > study01_final.csv
for %C in (breakfast_box juice_bottle pushpins screw_bag splicing_connectors) do for %M in (baseline scaling translation rotation swapping all) do python test_salad.py -c %C --experiment study01 --anomaly_mode %M --seed 42
python ablation.py results\study01 --stage evaluation > study01_evaluation.csv
```

.bat 内は %C と %M を %%C と %%M に変更。リダイレクト先には未使用の名前を指定する。
smoke は ImageNet ペナルティなしで比較から除外。10ステップでも正規化・最終評価には全分割が必要。
only01 は任意の追加実験。本比較は既定70000ステップ、バッチ1。複数 seed では同じ実験名で全条件を反復。

results\study01\手法\seed\カテゴリ に設定、モデル、training.json、final.csv を保存。
再評価は別の evaluation.csv。新規学習ディレクトリと各評価CSVは既存なら上書きせず停止。
実験名なしの baseline 評価は既定 ablation の該当ディレクトリがなければ従来の results\カテゴリ を参照。
学習時間はループ開始から終了まで（途中評価と保存を含み、初期化・最終評価を除く）。
by_method は手法ごとの [成功数, 試行数]。gate_rate は試行数 / ステップ数、
changed_rate は成功数 / ステップ数、success_rate は成功数 / 試行数。
論理・構造はそれぞれ正常対該当異常の画像 AUROC（%）。既存正規化後の Appearance 最大値、
Mahalanobis、Composition 最大値を加算。overall は論理・構造の等重み平均。
composition は Composition 単体の同じ平均。comp_logical と comp_structural も記録。
集計は同一実験・seed・カテゴリの baseline との差（ポイント）を出し、5カテゴリ完備時だけ mean5 を追加。
baseline 欠損時は差を空欄にする。試行率と成功率の違いも精度差の解釈に含める。
