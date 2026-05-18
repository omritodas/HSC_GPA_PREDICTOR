##Import Libaris

import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
import pickle 

##Load Data

df=pd.read_csv("bangladesh_student_performance.csv")

##Delete irelevent columns

if 'date' in df.columns:
    df.drop(columns=['date'], inplace=True)

##Splite the data for feature and target

X=df.drop(["hsc_result"],axis=1)
y=df['hsc_result']

##Split numerical and catagorical feature

numerical_features=X.select_dtypes(include=['int64','float64']).columns
catagorical_features=X.select_dtypes(include='object').columns

##Numerical Transformation

numerical_transfrom=Pipeline(
    steps=[
        ("impute",SimpleImputer(strategy='median')),
        ("scaling",StandardScaler())
    ]
)

##Catagorical Transformation

catagorical_transfrom=Pipeline(
    steps=[
        ("impute",SimpleImputer(strategy='most_frequent')),
        ("encoding",OneHotEncoder(handle_unknown='ignore'))
    ]
)

##Create pipeline for preprocess the feature

preprocessing=ColumnTransformer(
    transformers=[
        ("numerical",numerical_transfrom,numerical_features),
        ("catagorical",catagorical_transfrom,catagorical_features)
    ]
)

##Create Target model 

model=RandomForestRegressor(
    n_estimators=369,
    max_depth=10,
    min_samples_split=4,
    n_jobs=-1,
    random_state=42
)

##Create Pipeline to train the model

rf_pipe=Pipeline(
    steps=[
        ("preprocessing",preprocessing),
        ("model",model)
    ]
)

##split the data to train and test

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

##Evaluate the model

rf_pipe.fit(X_train,y_train)

y_pred=rf_pipe.predict(X_test)

rmse=np.sqrt(mean_squared_error(y_test,y_pred))

r2=r2_score(y_test,y_pred)

print("RMSE :",rmse)

print("R2 Score :",r2)

with open("student_rf.pkl",'wb') as f:
    pickle.dump(rf_pipe,f)

print("Random Forest model saved")


