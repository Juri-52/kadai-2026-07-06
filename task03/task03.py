import pandas as pd
import matplotlib.pyplot as plt
import setuptools
import japanize_matplotlib

from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# =========================================
# task03: カフェ店舗データを GMM でクラスタリングしよう
# =========================================

# TODO 1: cafe_stores_dirty.csv を読み込む
df = pd.read_csv("cafe_stores_dirty.csv")

# TODO 2: 汚い値を整理する
# - "人", "円", "%" などを取り除く
# - 欠損値を処理する
# - 使わない列を確認する
df["1日来客数"] = df["1日来客数"].str.replace(r"[^0-9.\-]","",regex=True)
df["1日来客数"] = pd.to_numeric(df["1日来客数"],errors="coerce")
df["平均客単価"] = df["平均客単価"].str.replace(r"[^0-9.\-]","",regex=True)
df["平均客単価"] = pd.to_numeric(df["平均客単価"],errors="coerce")
df["テイクアウト率"] = df["テイクアウト率"].str.replace(r"[^0-9.\-]","",regex=True)
df["テイクアウト率"] = pd.to_numeric(df["テイクアウト率"],errors="coerce")
df = df.fillna(0)
df = df.drop(["メモ"],axis=1)
print(df)

# TODO 3: 自分で特徴量に使う列を選ぶ
x = df[["1日来客数","平均客単価","回転率"]]

# TODO 4: StandardScaler で標準化する
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

# TODO 5: GaussianMixture で3クラスタに分ける
model_GM = GaussianMixture(n_components=3,random_state=0)
model_GM.fit(x_scaled)

# TODO 6: クラスタごとの人数と割合を print() で表示する
df["GMM"] = model_GM.predict(x_scaled)
print("クラスタごとの人数:",df["GMM"].value_counts(0))
print("クラスタごとの割合:",df["GMM"].value_counts(1))

# TODO 7: 同じ特徴量で KMeans も実行し、割合を比べる
model_KM = KMeans(n_clusters=3,random_state=0)
model_KM.fit(x_scaled)
df["KM"] = model_KM.predict(x_scaled)
print("クラスタごとの人数:",df["KM"].value_counts(0))
print("クラスタごとの割合:",df["KM"].value_counts(1))

# TODO 8: matplotlib で GMM のクラスタをグラフにする
# - 自分が選んだ特徴量のうち2つを使って散布図にする
# - クラスタごとに色を変える
# - タイトル、軸ラベル、凡例をつける
cluster = sorted(df["GMM"].unique())
colors = ["red","blue","green"]
colorMap = dict(zip(cluster,colors))

for cl,group in df.groupby("GMM"):
    plt.scatter(group["1日来客数"],group["平均客単価"],c=colorMap[cl],label=str(cl))
plt.title("標準化クラスタ（GMM）")
plt.xlabel("1日来客数")
plt.ylabel("平均客単価")
plt.legend()
plt.grid(True)
plt.show()

# TODO 9: GMM のクラスタ番号を列に追加し、task03_gmm_result.csv に保存する
df = df.drop(["KM"],axis=1)
df.to_csv("task03_gmm_result.csv",index=False,encoding="UTF-8")