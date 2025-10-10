import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score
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
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(x_train, y_train)

y_pred=rf_model.predict(x_test)
print(accuracy_score(y_test,y_pred))
print(precision_score(y_test,y_pred))
print(recall_score(y_test,y_pred))



def fun():
	st.header("Placement Prediction Project")
	st.info("Enter all the details properly")
	age = st.number_input("Enter your age: ", min_value=0, value=0, step=1)
	gen = st.radio("Enter your Gender: ",["Male","Female"])
	Stream = st.radio("Enter your Stream",["CSE","IT","CIVIL","MECHANICAL","OTHERS"])
	interns = st.number_input("Internships:", min_value=0, value=0, step=1)
	cgpa=st.number_input("CGPA:")
	back=st.number_input("Enter History of Backlogs: ",min_value=0, value=0, step=1)

	if gen == "Male":
		gen=1
	else: 
		gen=0

	if Stream == "CSE":
		Stream = 1
	elif Stream == "IT":
		Stream = 4
	elif Stream == "CIVIL":
		Stream = 3
	elif Stream == "MECHANICAL":
		Stream = 5
	else:
		Stream = 2

	li = [age,gen,Stream,interns,cgpa,back]
	x=st.button("SUBMIT")
	if x: 
		output = rf_model.predict([li])
		if output == 1:
			st.success("Yes, You got selected!")
		else:
			st.error("No, you did not get selected!")
fun()

#Step 4
#Building Streamlit app
