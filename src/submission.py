import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso

train = pd.read_csv('price_predictor/src/data/house_prices/train.csv')
test = pd.read_csv('price_predictor/src/data/house_prices/test.csv')

# Feature selection and separation

numeric_features = ['LotFrontage', 'LotArea', 'OverallQual', 'YearBuilt', 'YearRemodAdd', 'MasVnrArea', 'BsmtFinSF1', 'TotalBsmtSF', '1stFlrSF', '2ndFlrSF', 'GrLivArea', 'FullBath', 'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr', 'TotRmsAbvGrd', 'Fireplaces', 'GarageYrBlt', 'GarageCars', 'GarageArea', 'WoodDeckSF', 'OpenPorchSF', 'YrSold']
categoric_features = ['MSSubClass', 'MSZoning', 'LotShape', 'LandContour', 'LandSlope', 'Neighborhood', 'Condition1', 'BldgType', 'HouseStyle', 'RoofStyle', 'Exterior1st', 'Exterior2nd', 'MasVnrType', 'ExterQual', 'ExterCond', 'Foundation', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'Heating', 'HeatingQC', 'CentralAir', 'Electrical', 'KitchenQual', 'Functional', 'GarageType', 'GarageFinish', 'PavedDrive', 'SaleType', 'SaleCondition']

all_features = numeric_features + categoric_features

# Preprocessing

ids = test["Id"]

# test = test.drop(columns=['SalePrice'])
test = test[all_features]

features = train.drop(columns=['SalePrice'])
features = features[all_features]

for key in features.keys():
    if (numeric_features.count(key)):
        features[key] = features[key].fillna(features[key].median())
        test[key] = test[key].fillna(test[key].median())
    elif (categoric_features.count(key)):
        features[key] = features[key].fillna(features[key].mode())
        test[key] = test[key].fillna(test[key].mode())
    else:
        print("Warning: The features should have been pruned")

target = train['SalePrice']


# Numeric Pipeline

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("scaler", StandardScaler())
])

categoric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
    
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categoric", categoric_pipeline, categoric_features)
])

linear_predictor = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

ridge_predictor = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge())
])

lasso_predictor = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Lasso())
])

predictor = lasso_predictor
predictor.fit(features, target)

result = predictor.predict(test)

output = pd.DataFrame({"Id": ids, "SalePrice" : result})

output.to_csv("price_predictor/src/results/submission.csv", index=False)

print(output.values)

# output = [test['Id'], result]
# print(output)