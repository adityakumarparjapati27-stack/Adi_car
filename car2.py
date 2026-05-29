import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import pickle as pk 
import streamlit as st

cars_data = pd.read_csv('cardetails.csv')
print(cars_data.head())

cars_data.drop(columns=['torque'],inplace=True)
print(cars_data.head())

# null check krna h
 
y=cars_data.isnull().sum()
print(y)

cars_data.dropna(inplace=True)
print(cars_data.isnull().sum())


#dublicate check krna h
print(cars_data.duplicated().sum())

cars_data.drop_duplicates(inplace=True)
print(cars_data.duplicated().sum())

 
print(cars_data.info())
    
   

def car_brand_name(car_name):
    car_name = car_name.split()[0]
    return car_name.split()[0]

cars_data['name'] = cars_data['name'].apply(car_brand_name)
print(cars_data['name'].unique())

cars_data['mileage'] = cars_data['mileage'].str.split().str[0]

cars_data['engine'] = cars_data['engine'].str.split().str[0]

cars_data['max_power'] = cars_data['max_power'].str.split().str[0]

cars_data['mileage'] = pd.to_numeric(cars_data['mileage'], errors='coerce')
cars_data['engine'] = pd.to_numeric(cars_data['engine'], errors='coerce')
cars_data['max_power'] = pd.to_numeric(cars_data['max_power'], errors='coerce')
cars_data.dropna(inplace=True)

for col in cars_data.columns:
    print('Unique values of'  + col)
    print(cars_data[col].unique())
    print('-----------------------------')
    

cars_data.replace({'name': {'Maruti': 1, 'Skoda': 2, 'Honda': 3, 'Hyundai': 4, 'Toyota': 5, 'Ford': 6, 'Renault': 7,'Mahindra': 8, 'Tata': 9, 'Chevrolet': 10, 'Datsun': 11, 'Jeep': 12, 'Mercedes-Benz':13,'Mitsubishi':14, 'Audi':15, 'Volkswagen':16, 'BMW':17, 'Nissan':18, 'Lexus':19,
'Jaguar':20, 'Land':21, 'MG':22, 'Volvo':23, 'Daewoo':24, 'Kia':25, 'Fiat':26, 'Force':27, 'Ambassador':28, 'Ashok':29, 'Isuzu':30, 'Opel':31}}, inplace=True)

cars_data.replace({'transmission': {'Manual': 1, 'Automatic': 2}}, inplace=True)

cars_data.replace({'owner': {'First Owner': 1, 'Second Owner': 2, 'Third Owner': 3, 'Fourth & Above Owner': 4, 'Test Drive Car': 5}}, inplace=True)

cars_data.replace({'fuel': {'Petrol': 1, 'Diesel': 2, 'CNG': 3, 'LPG': 4}}, inplace=True)

cars_data.replace({'seller_type': {'Dealer': 1, 'Individual': 2, 'Trustmark Dealer': 3}}, inplace=True)

cars_data.reset_index(inplace=True)
cars_data.drop(columns=['index'], inplace=True)

input_data = cars_data.drop(columns=['selling_price'])
output_data = cars_data['selling_price']

x_train, x_test, y_train, y_test = train_test_split(input_data, output_data, test_size=0.2)

#model bnao abbb
model = LinearRegression()

model.fit(x_train, y_train)

predictions = model.predict(x_test)
print(predictions)

print(x_train.shape)

input_data_model = pd.DataFrame(input_data)
model.predict(input_data_model)

pk.dump(model, open('model.pkl', 'wb'))

model = pk.load(open('model.pkl', 'rb'))

st.header('Car Price Prediction ML Model')

cars_data = pd.read_csv('cardetails.csv')

def car_brand_name(car_name):
    car_name = car_name.split()[0]
    return car_name.split()[0]
cars_data['name'] = cars_data['name'].apply(car_brand_name)

name = st.selectbox('Select Car Brand', cars_data['name'].unique())
year = st.slider('Car Manufactuing year', 1994, 2024)
km_driven = st.slider('Car Kilometers Driven', 10, 500000)
fuel = st.select_slider('Select Car Fuel Type', cars_data['fuel'].unique())
seller_type = st.select_slider('Select Car Seller Type', cars_data['seller_type'].unique())
transmission = st.select_slider('Select Car Transmission Type', cars_data['transmission'].unique())
owner = st.select_slider('Select Car Owner Type', cars_data['owner'].unique())
mileage = st.slider('Car Mileage', 10, 50)
engine = st.slider('Car Engine CC', 500, 5000)  
max_power = st.slider('Car Max Power', 10, 500)
seats = st.slider('Car Seats', 2, 10)


if st.button('Predict Price'):
    input_data = pd.DataFrame({
        'name': [name],
        'year': [year],
        'km_driven': [km_driven],
        'fuel': [fuel],
        'seller_type': [seller_type],
        'transmission': [transmission],
        'owner': [owner],
        'mileage': [mileage],
        'engine': [engine],
        'max_power': [max_power],
        'seats': [seats]
    })
    
    input_data_model.replace({'owner': {'First Owner': 1, 'Second Owner': 2, 'Third Owner': 3, 'Fourth & Above Owner': 4, 'Test Drive Car': 5}}, inplace=True)
    
    input_data_model.replace({'fuel': {'Petrol': 1, 'Diesel': 2, 'CNG': 3, 'LPG': 4}}, inplace=True)

    input_data_model.replace({'seller_type': {'Dealer': 1, 'Individual': 2, 'Trustmark Dealer': 3}}, inplace=True)
    input_data_model.replace({'transmission': {'Manual': 1, 'Automatic': 2}}, inplace=True)
    
    
    
    car_price = model.predict(input_data_model)
    st.markdown(f'Predicted Car Price: {car_price[0]:.2f} Lakhs')
    
    
    
    