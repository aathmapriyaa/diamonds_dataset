import joblib 
model = joblib.load("diamonds_model.pkl")
print(model.predict([[0.23,2,1,3,61.5,55.0,3.95,3.98,2.43]]))  