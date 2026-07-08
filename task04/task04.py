import pandas as pd
import matplotlib.pyplot as plt
import setuptools
import japanize_matplotlib

from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# =========================================
# task04: アプリ利用データを GMM でクラスタリングしよう
# =========================================

# TODO 1: app_usage_dirty.json を読み込む
df = pd.read_json("app_usage_dirty.json")

# TODO 2: 汚い値を整理する
# - "min", "回" などを取り除く
# - 欠損値を処理する
# - 学習に使わない列を確認する
print(df.dtypes)
df["年齢"] = df["年齢"].str.replace(r"[^0-9,\-]","",regex=True)
df["年齢"] = pd.to_numeric(df["年齢"],errors="coerce")
df["1日利用分"] = df["1日利用分"].str.replace(r"[^0-9,\-]","",regex=True)
df["1日利用分"] = pd.to_numeric(df["1日利用分"],errors="coerce")
df["起動回数"] = df["起動回数"].str.replace(r"[^0-9,\-]","",regex=True)
df["起動回数"] = pd.to_numeric(df["起動回数"],errors="coerce")
df["課金額"] = df["課金額"].str.replace(r"[^0-9,\-]","",regex=True)
df["課金額"] = pd.to_numeric(df["課金額"],errors="coerce")
df["通知クリック率"] = df["通知クリック率"].str.replace(r"[^0-9,\-]","",regex=True)
df["通知クリック率"] = pd.to_numeric(df["通知クリック率"],errors="coerce")
df = df.fillna(0)

# TODO 3: 自分で特徴量に使う列を選ぶ
x = df[["1日利用分","起動回数","課金額"]]

# TODO 4: StandardScaler で標準化する
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

# TODO 5: GaussianMixture で4クラスタに分ける
model_GM = GaussianMixture(n_components=4,random_state=0)
model_GM.fit(x_scaled)

# TODO 6: クラスタごとの人数と割合を print() で表示する
df["GMM"] = model_GM.predict(x_scaled)
print("クラスタごとの人数:",df["GMM"].value_counts(0))
print("クラスタごとの割合:",df["GMM"].value_counts(1))

# TODO 7: 同じ特徴量で KMeans も実行し、割合を比べる
model_KM = KMeans(n_clusters=4,random_state=0)
model_KM.fit(x_scaled)
df["KM"] = model_KM.predict(x_scaled)
print("クラスタごとの人数:",df["KM"].value_counts(0))
print("クラスタごとの割合:",df["KM"].value_counts(1))

# TODO 8: matplotlib で GMM のクラスタをグラフにする
# - 自分が選んだ特徴量のうち2つを使って散布図にする
# - クラスタごとに色を変える
# - タイトル、軸ラベル、凡例をつける
cluster = sorted(df["GMM"].unique())
colors = ["red","blue","green","purple"]
colorMap = dict(zip(cluster,colors))

for cl,group in df.groupby("GMM"):
    plt.scatter(group["1日利用分"],group["起動回数"],c=colorMap[cl],label=str(cl))
plt.title("標準化クラスタ（GMM）")
plt.xlabel("1日利用分")
plt.ylabel("起動回数")
plt.legend()
plt.grid(True)
plt.show()

# TODO 9: GMM のクラスタ番号を列に追加し、task04_gmm_result.csv に保存する
df = df.drop(["KM"],axis=1)
df.to_csv("task04_gmm_result.csv",index=False,encoding="UTF-8")