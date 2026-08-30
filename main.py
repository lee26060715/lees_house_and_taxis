import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

'''
| 컬럼              | 의미                          |
| --------------- | --------------------------- |
| `Id`            | 주택 식별번호                     |
| `MSSubClass`    | 주택 유형 분류 코드                 |
| `MSZoning`      | 용도지역(주거·상업 등)               |
| `LotFrontage`   | 도로와 맞닿은 대지 전면 길이(ft)        |
| `LotArea`       | 대지 면적(ft²)                  |
| `Street`        | 진입 도로의 포장 유형                |
| `Alley`         | 골목길 접근 유형                   |
| `LotShape`      | 대지 모양                       |
| `LandContour`   | 대지의 평탄/고저 형태                |
| `Utilities`     | 이용 가능한 수도·전기 등 기반시설         |
| `LotConfig`     | 대지 배치 형태(모서리 대지 등)          |
| `LandSlope`     | 대지 경사도                      |
| `Neighborhood`  | 주택이 위치한 동네/지역               |
| `Condition1`    | 주택 주변의 주요 입지 조건             |
| `Condition2`    | 주택 주변의 추가 입지 조건             |
| `BldgType`      | 건물 유형(단독주택·타운하우스 등)         |
| `HouseStyle`    | 주택 구조/층수 스타일                |
| `OverallQual`   | **주택의 전반적인 자재·마감 품질**       |
| `OverallCond`   | **주택의 전반적인 현재 상태**          |
| `YearBuilt`     | 건축 연도                       |
| `YearRemodAdd`  | 리모델링/증축 연도                  |
| `RoofStyle`     | 지붕 형태                       |
| `RoofMatl`      | 지붕 재료                       |
| `Exterior1st`   | 주 외벽 마감재                    |
| `Exterior2nd`   | 보조 외벽 마감재                   |
| `MasVnrType`    | 벽돌/석재 베니어(장식 외장) 종류         |
| `MasVnrArea`    | 벽돌/석재 베니어 면적(ft²)           |
| `ExterQual`     | 외장재 품질                      |
| `ExterCond`     | 외장재 현재 상태                   |
| `Foundation`    | 기초 구조 종류                    |
| `BsmtQual`      | 지하실 높이/전반적 품질               |
| `BsmtCond`      | 지하실 현재 상태                   |
| `BsmtExposure`  | 지하실의 외부 노출 정도(워크아웃/창 등)     |
| `BsmtFinType1`  | 지하실 주요 마감 공간 유형/등급          |
| `BsmtFinSF1`    | 지하실 주요 마감 공간 면적(ft²)        |
| `BsmtFinType2`  | 지하실 보조 마감 공간 유형/등급          |
| `BsmtFinSF2`    | 지하실 보조 마감 공간 면적(ft²)        |
| `BsmtUnfSF`     | 지하실 미마감 면적(ft²)             |
| `TotalBsmtSF`   | **전체 지하실 면적(ft²)**          |
| `Heating`       | 난방 방식                       |
| `HeatingQC`     | 난방 시설 품질/상태                 |
| `CentralAir`    | 중앙 냉방(에어컨) 유무               |
| `Electrical`    | 전기 설비 방식                    |
| `1stFlrSF`      | **1층 면적(ft²)**              |
| `2ndFlrSF`      | **2층 면적(ft²)**              |
| `LowQualFinSF`  | 저품질 마감 공간 면적(ft²)           |
| `GrLivArea`     | **지상층 전체 생활공간 면적(ft²)**     |
| `BsmtFullBath`  | 지하실의 완전 욕실 수                |
| `BsmtHalfBath`  | 지하실의 반쪽 욕실 수                |
| `FullBath`      | 지상층 완전 욕실 수                 |
| `HalfBath`      | 지상층 반쪽 욕실 수                 |
| `BedroomAbvGr`  | 지상층 침실 수                    |
| `KitchenAbvGr`  | 지상층 주방 수                    |
| `KitchenQual`   | 주방 품질                       |
| `TotRmsAbvGrd`  | 지상층 전체 방 수(욕실 제외)           |
| `Functional`    | 주택 기능상의 상태/결함 정도            |
| `Fireplaces`    | 벽난로 수                       |
| `FireplaceQu`   | 벽난로 품질                      |
| `GarageType`    | 차고 형태/위치                    |
| `GarageYrBlt`   | 차고 건축 연도                    |
| `GarageFinish`  | 차고 내부 마감 상태                 |
| `GarageCars`    | **차고 수용 차량 수**              |
| `GarageArea`    | **차고 면적(ft²)**              |
| `GarageQual`    | 차고 품질                       |
| `GarageCond`    | 차고 현재 상태                    |
| `PavedDrive`    | 진입로 포장 여부                   |
| `WoodDeckSF`    | 목재 데크 면적(ft²)               |
| `OpenPorchSF`   | 개방형 현관/포치 면적(ft²)           |
| `EnclosedPorch` | 폐쇄형 현관/포치 면적(ft²)           |
| `3SsnPorch`     | 3계절용 포치 면적(ft²)             |
| `ScreenPorch`   | 방충망이 설치된 포치 면적(ft²)         |
| `PoolArea`      | 수영장 면적(ft²)                 |
| `PoolQC`        | 수영장 품질                      |
| `Fence`         | 울타리 품질/유형                   |
| `MiscFeature`   | 기타 부대시설                     |
| `MiscVal`       | 기타 부대시설의 가치($)              |
| `MoSold`        | 판매 월                        |
| `YrSold`        | 판매 연도                       |
| `SaleType`      | 판매 방식                       |
| `SaleCondition` | 판매 당시의 조건/상황                |
| `SalePrice`     | **주택 판매가격($) — 우리가 예측할 타깃** |


'''

# # 특징 고르기
# features = [
#     "OverallQual",
#     "GrLivArea",
#     "YearBuilt",
#     "GarageCars",
#     "TotalBsmtSF",
#     "FullBath",
#     "YearRemodAdd",
#     "Fireplaces"
#     ]
#
# # 전처리
# # 결측치 처리기 만들기
# imputer = SimpleImputer(strategy="median")
#
# # train의 8개 feature로 기준 학습 + 변환
# X = imputer.fit_transform(train[features])
#
# # test는 train에서 배운 중앙값으로만 변환
# X_test = imputer.transform(test[features])
#
# y = np.log1p(train["SalePrice"])


numeric_features = [
    "OverallQual",
    "GrLivArea",
    "YearBuilt",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "YearRemodAdd",
    "Fireplaces"
]

categorical_features = ["Neighborhood"]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

X = preprocessor.fit_transform(train)
X_test = preprocessor.transform(test)

y = np.log1p(train["SalePrice"])


# 학습
m = RandomForestRegressor(n_estimators=100 , random_state=42, max_depth=20)
m.fit(X,y)

# 예측
result = m.predict(X_test)
result = np.expm1(result)
test["SalePrice"] = result

# 결과 저장
test[["Id", "SalePrice"]].to_csv("data/result.csv", index=False)


# print("원본 데이터:", train.shape)
# print("dropna 후:", train.dropna().shape)
#
# before = len(train)
# after = len(train.dropna())
#
# print("원본:", before)
# print("dropna 후:", after)
# print("남은 비율:", after / before * 100)