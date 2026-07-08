import pandas as pd
import matplotlib.pyplot as plt
import setuptools
import japanize_matplotlib

from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# =========================================
# task02: EC顧客データを GMM でクラスタリングしよう
# =========================================

# TODO 1: ec_customers_dirty.json を読み込む
df = pd.read_json("ec_customers_dirty.json")

# TODO 2: 汚い値を整理する
# - 金額のカンマや "円" を取り除く
# - 欠損値を処理する
# - モデルに使わない文字列列をどうするか考える
df["年齢"] = df["年齢"].str.replace(r"[^0-9.\-]","",regex=True)
df["年齢"] = pd.to_numeric(df["年齢"],errors="coerce")
df["購入回数"] = df["購入回数"].str.replace(r"[^0-9.\-]","",regex=True)
df["購入回数"] = pd.to_numeric(df["購入回数"],errors="coerce")
df["合計購入金額"] = df["合計購入金額"].str.replace(r"[^0-9.\-]","",regex=True)
df["合計購入金額"] = pd.to_numeric(df["合計購入金額"],errors="coerce")
df["平均購入金額"] = df["平均購入金額"].str.replace(r"[^0-9.\-]","",regex=True)
df["平均購入金額"] = pd.to_numeric(df["平均購入金額"],errors="coerce")
df["年齢"] = df["年齢"].fillna(0)
df["レビュー平均"] = df["レビュー平均"].fillna(0)
df = df.drop(["メモ"],axis=1)
print(df)

# TODO 3: 自分で特徴量に使う列を選ぶ
x = df[["購入回数","合計購入金額","平均購入金額"]]

# TODO 4: StandardScaler で標準化する
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

# TODO 5: GaussianMixture で3クラスタに分ける
model_GM = GaussianMixture(n_components=3,random_state=0)
model_GM.fit(x_scaled)

# TODO 6: クラスタごとの人数と割合を print() で表示する
df["GMM"] = model_GM.predict(x_scaled)
print("クラスタごとの人数:",df["GMM"].value_counts())
print("クラスタごとの割合:",df["GMM"].value_counts(normalize=True)*100)

# TODO 7: 同じ特徴量で KMeans も実行し、割合を比べる
model_KM = KMeans(n_clusters=3,random_state=0)
model_KM.fit(x_scaled)
df["KM"] = model_KM.predict(x_scaled)
print("クラスタごとの人数",df["KM"].value_counts())
print("クラスタごとの割合",df["KM"].value_counts(normalize=True)*100)

# TODO 8: matplotlib で GMM のクラスタをグラフにする
# - 自分が選んだ特徴量のうち2つを使って散布図にする
# - クラスタごとに色を変える
# - タイトル、軸ラベル、凡例をつける
cluster = sorted(df["GMM"].unique())
colors = ["red","blue","green"]
colorMap = dict(zip(cluster,colors))

for cl,group in df.groupby("GMM"):
    plt.scatter(group["購入回数"],group["合計購入金額"],c=colorMap[cl],label=str(cl))
plt.title("標準化クラスタ（GMM）")
plt.xlabel("購入回数")
plt.ylabel("合計購入金額")
plt.legend()
plt.grid(True)
plt.show()

# TODO 9: GMM のクラスタ番号を列に追加し、task02_gmm_result.csv に保存する
df = df.drop(["KM"],axis=1)
df.to_csv("task02_gmm_result.csv",index=False,encoding="UTF-8")