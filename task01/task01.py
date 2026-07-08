import pandas as pd
import matplotlib.pyplot as plt
import setuptools
import japanize_matplotlib

from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# =========================================
# task01: 学生の学習データを GMM でクラスタリングしよう
# =========================================

# TODO 1: students_learning_dirty.csv を読み込む
df = pd.read_csv("students_learning_dirty.csv")

# TODO 2: 汚い値を整理する
# - 数字に見える文字列を数値にする
# - 欠損値を処理する
# - 学習に使わない列を残すか消すか考える
df["勉強時間"] = df["勉強時間"].str.replace("時間","",regex=False)
df["勉強時間"] = pd.to_numeric(df["勉強時間"],errors="coerce")
df["出席率"] = df["出席率"].str.replace("%","",regex=False)
df["出席率"] = pd.to_numeric(df["出席率"],errors="coerce")
df["課題提出率"] = df["課題提出率"].str.replace("%","",regex=False)
df["課題提出率"] = pd.to_numeric(df["課題提出率"],errors="coerce")
df = df.fillna(0)
df = df.drop(["メモ"],axis=1)
print(df)

# TODO 3: 自分で特徴量に使う列を選ぶ
# - すべての列を使わない
# - 学習状況を分けるのに役立ちそうな列を選ぶ
x = df[["勉強時間","出席率","課題提出率"]]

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
    plt.scatter(group["勉強時間"],group["出席率"],c=colorMap[cl],label=str(cl))
plt.title("標準化クラスタ（GMM）")
plt.xlabel("勉強時間")
plt.ylabel("出席率")
plt.legend()
plt.grid(True)
plt.show()

# TODO 9: GMM のクラスタ番号を列に追加し、task01_gmm_result.csv に保存する
df = df.drop(["KM"],axis=1)
df.to_csv("task01_gmm_result.csv",index=False,encoding="UTF-8")