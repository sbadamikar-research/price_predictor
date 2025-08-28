import pandas as pd
import numpy as np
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

LIMIT_OVERFIT = 0.5     # Do better on the training set by more than 10%
LIMIT_UNDERFIT = 0.5    # Do better on the testing set by more than 10% ?

train = pd.read_csv('price_predictor/src/data/house_prices/train.csv')
test = pd.read_csv('price_predictor/src/data/house_prices/test.csv')

data = pd.concat([train, test])
features = data.drop(columns=['SalePrice'])
target = data['SalePrice']

# Feature selection and separation
# print(features.info())
numeric_features = ['LotFrontage', 'LotArea', 'OverallQual', 'OverallCond', 'YearBuilt', 
                    'YearRemodAdd', 'MasVnrArea', 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 
                    'TotalBsmtSF', '1stFlrSF', '2ndFlrSF', 'LowQualFinSF', 'GrLivArea', 
                    'BsmtFullBath', 'BsmtHalfBath', 'FullBath', 'HalfBath', 'BedroomAbvGr', 
                    'KitchenAbvGr', 'TotRmsAbvGrd', 'Fireplaces', 'GarageYrBlt', 'GarageCars', 
                    'GarageArea', 'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 
                    'ScreenPorch', 'PoolArea', 'MiscVal', 'MoSold', 'YrSold']

categoric_features = ['MSSubClass', 'MSZoning', 'Street', 'Alley', 'LotShape', 'LandContour', 
                      'Utilities', 'LotConfig', 'LandSlope', 'Neighborhood', 'Condition1', 
                      'Condition2', 'BldgType', 'HouseStyle', 'RoofStyle', 'RoofMatl', 
                      'Exterior1st', 'Exterior2nd', 'MasVnrType', 'ExterQual', 'ExterCond', 
                      'Foundation', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 
                      'BsmtFinType2', 'Heating', 'HeatingQC', 'CentralAir', 'Electrical', 
                      'KitchenQual', 'Functional', 'FireplaceQu', 'GarageType', 'GarageFinish', 
                      'GarageQual', 'GarageCond', 'PavedDrive', 'PoolQC', 'Fence', 'MiscFeature', 
                      'SaleType', 'SaleCondition']

all_features = numeric_features + categoric_features

# Preprocessing
for feat in numeric_features:
    features[feat] = features[feat].fillna(features[feat].median())

for feat in categoric_features:
    features[feat] = features[feat].fillna(features[feat].mode())

target = target.fillna(target.median())


X_train, X_test, y_train, y_test = train_test_split(features, target, test_size = 0.2)

# Numeric Pipeline

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("scaler", StandardScaler())
])

categoric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("scaler", OneHotEncoder(handle_unknown="ignore"))
])

overfit = [[],[],[]]
underfit = [[], [], []]
wellfit = [[], [], []]

training_scores = [[], [], []]
testing_scores = [[], [], []]
    
for i, feature in enumerate(all_features):
    
    feat = [feature]
    if (numeric_features.count(feature)):
        preprocessor = ColumnTransformer([
            ("numeric", numeric_pipeline, feat)
        ])
    elif (categoric_features.count(feature)):
        preprocessor = ColumnTransformer([
            ("categoric", categoric_pipeline, feat)
        ])
    else:
        print("Wtf happened here?")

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

    predictors = [linear_predictor, ridge_predictor, lasso_predictor]
    
    for j, predictor in enumerate(predictors):
        predictor.fit(X_train, y_train)
        
        s_train = predictor.score(X_train, y_train)
        s_test = predictor.score(X_test, y_test)
        
        training_scores[j].append(s_train)
        testing_scores[j].append(s_test)
        
        if ((s_train - s_test) / s_train) > LIMIT_OVERFIT:
            overfit[j].append(feature)
        elif ((s_test - s_train) / s_test) > LIMIT_UNDERFIT:
            underfit[j].append(feature)
        else:
            wellfit[j].append(feature)

for m in wellfit:
    print(m)
        
bar_width = 0.1  # Width of each individual bar
r = []
r.append(np.arange(len(all_features)))  # X-coordinates for the first set of bars
r.append([x + bar_width for x in r[0]])  # X-coordinates for the second set of bars
r.append([x + bar_width * 2 for x in r[0]])  # X-coordinates for the third set of bars
r.append([x + bar_width * 3 for x in r[0]])  # X-coordinates for the third set of bars
r.append([x + bar_width * 4 for x in r[0]])  # X-coordinates for the third set of bars
r.append([x + bar_width * 5 for x in r[0]])  # X-coordinates for the third set of bars

train_colors = ['indianred', 'brown', 'maroon']
test_colors = ['olivedrab', 'forestgreen', 'darkgreen']

for k in range(len(training_scores)):
    plt.bar(r[k], training_scores[k], width=bar_width, color = train_colors[k])
    
for k in range(len(training_scores)):
    plt.bar(r[(k+3)], testing_scores[k], width=bar_width, color = test_colors[k])

plt.title("Model scores trained on individual categories")
plt.legend(["Linear Training", "Ridge Training", "Lasso Training", "Linear Testing", "Ridge Testing", "Lasso Testing"])
# plt.xlabel("Feature")
plt.ylabel("Score")

plt.xticks([r + bar_width for r in range(len(all_features))], all_features, rotation = 80) # Center x-axis labels

# plt.grid(visible=True)
plt.show()
