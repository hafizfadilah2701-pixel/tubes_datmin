import streamlit as st
import pickle
import pandas as pd

# Load model dan scaler pkl yang sudah disimpan tadi
with open('model_user_behavior.pkl', 'rb') as f:
    model_deployed = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler_deployed = pickle.load(f)

st.title("Klasifikasi Perilaku Pengguna HP")
st.write("Silakan masukkan data aktivitas di bawah untuk memprediksi kategori perilaku pengguna.")

# Form Input Web berdasarkan kolom dataset kalian
app_usage = st.number_input("App Usage Time (menit/hari)", min_value=0.0, max_value=1440.0, value=200.0)
screen_on = st.number_input("Screen On Time (jam/hari)", min_value=0.0, max_value=24.0, value=4.0)
num_apps = st.number_input("Number of Apps Installed", min_value=0, max_value=500, value=40)
data_usage = st.number_input("Data Usage (MB/hari)", min_value=0.0, max_value=50000.0, value=500.0)

device_option = st.selectbox("Device Model", ["Google Pixel 5", "OnePlus 9", "Samsung Galaxy S21", "Xiaomi Mi 11", "iPhone 12"])
os_option = st.selectbox("Operating System", ["Android", "iOS"])
gender_option = st.selectbox("Gender", ["Male", "Female"])

# Tombol Eksekusi Prediksi di Web
if st.button("Prediksi Kategori Perilaku"):
    # 1. Jalankan proses scaling data numerik inputan baru agar sinkron dengan model kalian
    input_numeric = pd.DataFrame([{
        'Screen On Time (hours/day)': screen_on,
        'App Usage Time (min/day)': app_usage,
        'Number of Apps Installed': num_apps,
        'Data Usage (MB/day)': data_usage
    }])
    scaled_numeric = scaler_deployed.transform(input_numeric)

    # 2. Mapping One-Hot Encoding manual dari pilihan user web
    dev_pixel = 1 if device_option == "Google Pixel 5" else 0
    dev_oneplus = 1 if device_option == "OnePlus 9" else 0
    dev_samsung = 1 if device_option == "Samsung Galaxy S21" else 0
    dev_xiaomi = 1 if device_option == "Xiaomi Mi 11" else 0
    dev_iphone = 1 if device_option == "iPhone 12" else 0

    os_android = 1 if os_option == "Android" else 0
    os_ios = 1 if os_option == "iOS" else 0

    gender_female = 1 if gender_option == "Female" else 0
    gender_male = 1 if gender_option == "Male" else 0

    # 3. Susun sesuai urutan 13 kolom df_encoded kelompok kalian
    final_input = pd.DataFrame([{
        'Screen On Time (hours/day)': scaled_numeric[0][0],
        'App Usage Time (min/day)': scaled_numeric[0][1],
        'Number of Apps Installed': scaled_numeric[0][2],
        'Data Usage (MB/day)': scaled_numeric[0][3],
        'Device Model_Google Pixel 5': dev_pixel,
        'Device Model_OnePlus 9': dev_oneplus,
        'Device Model_Samsung Galaxy S21': dev_samsung,
        'Device Model_Xiaomi Mi 11': dev_xiaomi,
        'Device Model_iPhone 12': dev_iphone,
        'Operating System_Android': os_android,
        'Operating System_iOS': os_ios,
        'Gender_Female': gender_female,
        'Gender_Male': gender_male
    }])

    # Eksekusi Prediksi Akhir
    prediction = model_deployed.predict(final_input)
    st.success(f"Hasil Analisis Web: Pengguna ini diklasifikasikan sebagai -> **{prediction[0]}**")
