import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report
import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn import  linear_model, metrics
from sklearn.neural_network import MLPClassifier
from sklearn import preprocessing
from sklearn.ensemble import RandomForestClassifier

#Step 1
#Loading the dataset:

df= pd.read_csv("dataset1.csv")

#Step 2
#Data preproccessing
assert "Stream" in df.columns, f"Stream column missing! Columns are: {df.columns.tolist()}"


le=LabelEncoder()
df["Stream"] = le.fit_transform(df["Stream"])

x=df.pop("Stream")
df.insert(2,"Stream",x)


x=le.fit_transform(df["Gender"].tolist())
df.drop("Gender",axis=1,inplace=True)
df.insert(1,"Gender",x)

#Step 3
#Building our model

x_train,x_test,y_train,y_test=train_test_split(df[['Age','Gender','Stream','Internships','CGPA','HistoryOfBacklogs']],df.PlacedOrNot,test_size=0.2)
model=LogisticRegression(random_state=42)
model.fit(x_train,y_train)
# clf = MLPClassifier(solver='adam', alpha=1e-5,
#                     hidden_layer_sizes=(10,5), random_state=42,n_iter_no_change = 20)

# clf.fit(x_train, y_train)
# rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
# rf_model.fit(x_train, y_train)


y_pred=model.predict(x_test)
print("Accuracy",accuracy_score(y_test,y_pred))
print("precison",precision_score(y_test,y_pred))
print("recall_score",recall_score(y_test,y_pred))
print("f1_score",f1_score(y_test,y_pred))
print("confusion matrix:")
print(confusion_matrix(y_test,y_pred))
print("classification report:")
print(classification_report(y_test,y_pred))
