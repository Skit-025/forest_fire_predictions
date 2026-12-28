from flask import Flask,request,jsonify,render_template
import numpy as np
import pandas as pd
import pickle as pk
from sklearn.preprocessing import StandardScaler

# gateway interface
application=Flask(__name__)
app=application

#import ridge regressor and standard scaler pickle
model=pk.load(open('models/lasso_cv_algerian.pkl','rb'))
standard_scaler=pk.load(open('models/scaling.pkl','rb'))

@app.route("/")
def home():
    return render_template('index.html')

@app.route("/predictdata",methods=['GET','POST'])
def predict_data():
    if request.method=='POST':
        """'TEMPERATURE', 'RH', 'WS', 'RAIN', 'FFMC','DMC', 'DC', 'ISI', 'BUI'"""
        TEMPERATURE=float(request.form.get("TEMPERATURE"))
        RH=float(request.form.get("RH"))
        WS=float(request.form.get("WS"))
        RAIN=float(request.form.get("RAIN"))
        FFMC=float(request.form.get("FFMC"))
        DMC=float(request.form.get("DMC"))
        DC=float(request.form.get("DC"))
        ISI=float(request.form.get("ISI"))
        BUI=float(request.form.get("BUI"))
        # Scale  them
        new_data_scaled=standard_scaler.transform([[TEMPERATURE, RH, WS, RAIN, FFMC,DMC, DC, ISI, BUI]])
        result=model.predict(new_data_scaled)
        return render_template('home.html',results=result[0])
    else:
        return render_template('home.html')

if __name__ == "__main__":
    app.run(host="0.0.0.0",port=5000,debug=False)