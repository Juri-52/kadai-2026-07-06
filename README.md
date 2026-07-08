# GMM と KMeans 課題

教師なし学習の練習問題です。

今回は **GMM（Gaussian Mixture Model）** を中心に使い、最後に **KMeans** と結果を比べます。
データには正解ラベルがありません。
自分で特徴量に使う列を選び、クラスタを作り、割合を確認してください。

各データには、モデルに直接使わない列、欠損値、余分な文字、表記ゆれが入っています。
すべての列をそのまま使わず、学習に必要だと思う列だけを pandas で選んでください。

## インストール

```bash
pip install -r requirements.txt
```

## 課題

1. `task01/task01.py`: 学生の学習データを GMM で3グループに分け、KMeans と割合を比べる
2. `task02/task02.py`: EC顧客データを GMM で3グループに分け、KMeans と割合を比べる
3. `task03/task03.py`: カフェ店舗データを GMM で3グループに分け、KMeans と割合を比べる
4. `task04/task04.py`: アプリ利用データを GMM で4グループに分け、KMeans と割合を比べる
5. `task05/task05.py`: 観光客データを GMM で3グループに分け、KMeans と割合を比べる

## どの課題でもやること

- CSV または JSON を pandas で読み込む
- 汚い値を整理する
- 自分で特徴量の列を選ぶ
- 必要なら欠損値を平均値などで補う
- `StandardScaler` で標準化する
- `GaussianMixture` でクラスタを作る
- 各クラスタの人数と割合を表示する
- 同じ特徴量で `KMeans` も実行する
- GMM と KMeans の割合の違いを比べる
- matplotlib で GMM のクラスタをグラフにする
- GMM の結果を新しい CSV ファイルに保存する

## ヒント

### なぜ標準化するのか

「年齢」と「購入金額」のように単位が違う列をそのまま使うと、大きい数字の列が強く影響します。
`StandardScaler` を使うと、列ごとの大きさをそろえることができます。

### GMM と KMeans の違い

KMeans は、データをはっきり1つのグループに分けます。

GMM は、データがいくつかの正規分布から作られたと考えます。
そのため、グループの形が丸くない場合や、重なりがある場合にも使いやすいです。

### 割合の見方

`value_counts(normalize=True)` を使うと、クラスタごとの割合を確認できます。

```python
df["gmm_cluster"].value_counts(normalize=True) * 100
```

### 文字が混ざった数字を数値にする

これは、数字ではない文字を消すための正規表現です。

```python
df[column] = df[column].astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
```

たとえば、`80%` は `80` に、`12,000円` は `12000` になります。

### クラスタ番号を順番に取り出す

これは、クラスタ番号を重複なしで取り出し、小さい順に並べるコードです。

```python
sorted(df["gmm_cluster"].unique())
```

グラフでクラスタごとに色を変えたいときに使います。
