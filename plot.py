import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

train = pd.read_csv("data/train.csv")

# sns.histplot(train["SalePrice"], kde=True)
# plt.show()
#
# sns.histplot(np.log1p(train["SalePrice"]), kde=True)
# plt.show()

# # 수치형 데이터만 선택
# numeric_train = train.select_dtypes(include="number")
# # SalePrice와의 상관계수
# corr = numeric_train.corr()["SalePrice"]
# # 상관관계가 강한 순서대로 확인
# print(corr.abs().sort_values(ascending=False).head(15))
# numeric_train = train.select_dtypes(include="number")
# sns.heatmap(
#     data=numeric_train.corr(),
#     cmap="Blues"
# )
# plt.show()

plt.figure(figsize=(12, 6))
sns.boxplot(data=train, x="Neighborhood", y="SalePrice")
plt.xticks(rotation=90)
plt.show()

'''
실험 0  기본 모델                  0.20369
실험 1  SalePrice 로그 변환       ???
실험 2  feature 추가              ???
실험 3  결측치 처리 개선           ???
실험 4  모델/파라미터 변경          ???
'''

