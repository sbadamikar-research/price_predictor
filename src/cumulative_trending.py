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
test = pd.read_csv('price_predictor/src/data/house_prices/train.csv')

data = pd.concat([train, test])
features = data.drop(columns=['SalePrice'])
target = data['SalePrice']

X_train, X_test, y_train, y_test = train_test_split(features, target, test_size = 0.2, random_state = 42)

# Feature selection and separation
print(features.keys())
numeric_features = ['OverallQual', 'OverallCond', 'LotArea', 'YearBuilt', 
                    'YearRemodAdd', 'BedroomAbvGr', 'FullBath', 'HalfBath',
                    'KitchenAbvGr', 'Fireplaces', 'GarageCars']
categoric_features = ['Street', 'Alley', 'LotShape', 'LotConfig']

# Numeric Pipeline

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("scaler", StandardScaler())
])

categoric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("scaler", OneHotEncoder(handle_unknown="ignore"))
])


training_scores = [[], [], []]
testing_scores = [[], [], []]
    
for n in range(1, len(numeric_features)+1):
    
    feats = numeric_features[0:n]
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, feats),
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

    predictors = [linear_predictor, ridge_predictor, lasso_predictor]

    for i, predictor in enumerate(predictors):
        predictor.fit(X_train, y_train)
        
        training_scores[i].append(predictor.score(X_train, y_train))
        testing_scores[i].append(predictor.score(X_test, y_test))

print(training_scores)
print(testing_scores)

for score in training_scores:
    plt.plot(score, '*')
    plt.legend(["Linear Regression", "Ridge Regression", "Lasso Regression"])
    plt.xlabel("Number of features")
    plt.ylabel("Score")
    plt.grid(visible=True)
plt.show()