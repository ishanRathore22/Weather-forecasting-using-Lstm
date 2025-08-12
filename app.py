import pandas as pd 
import numpy as np 
from matplotlib import pyplot as plt 
import streamlit as st 
import joblib 
import tensorflow as tf 
from tensorflow import keras 
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model


model=load_model('lstm_weather_model.h5',compile=False)
scaler=joblib.load('scaler.pkl')


st.title("🌤 Multivariate Weather Forecasting using LSTM")
st.write("Upload your last 24 hours of weather data to forecast the next 6 hours.")

file=st.file_uploader("Upload a CSV File (24 rows minimum)",type=['csv'])
if file is not None:
    input_df=pd.read_csv(file)
    if len(input_df)<24:
        st.error('Upload at least 24 rows')

    else:
        input_df=input_df[['Temperature','Humidity','WindSpeed','Pressure']]
        input_scaled=scaler.fit_transform(input_df[-24:])
        input_scaled=input_scaled.reshape(1,24,4)

        prediction=model.predict(input_scaled)
        prediction=prediction.reshape(6,4)
        pred_inv=scaler.inverse_transform(prediction)

        pred_df=pd.DataFrame(pred_inv,columns=input_df.columns)
        st.subheader('📊 Predicted Weather for Next 6 Hours')
        st.dataframe(pred_df)


        st.subheader("🌡 Temperature Forecast")
        plt.plot(pred_df['Temperature'], label='Predicted Temp')
        plt.xlabel("Next 6 Hours")
        plt.ylabel("Temperature")
        plt.legend()
        st.pyplot(plt.gcf())



