import streamlit as st
import pandas as pd
import pickle as pk
import os

st.set_page_config(page_title="Credit Predictor", layout="centered")
st.header('Приложение для прогнозирования кредита')

# 1. Загрузка модели
file_path = 'loan_approval_model.pkl'

@st.cache_resource
def load_data():
    if not os.path.exists(file_path):
        return None, "Файл не найден"
    try:
        with open(file_path, 'rb') as f:
            data = pk.load(f)
        return data, None
    except Exception as e:
        return None, str(e)

data, error = load_data()

if error:
    st.error(f"❌ Ошибка загрузки: {error}")
    st.stop()

# Распаковка
if isinstance(data, dict):
    model = data.get('model')
    scaler = data.get('scaler')
else:
    model = data
    scaler = None

# --- Ввод данных (Интерфейс) ---
col1, col2 = st.columns(2)

with col1:
    no_of_dep = st.number_input('Иждивенцы', 0, 10, 0)
    grad = st.selectbox('Образование', ['Graduate', 'Not Graduate'])
    self_emp = st.selectbox('Самозанятый', ['Yes', 'No'])
    cibil = st.slider('Рейтинг CIBIL', 1000, 900, 300)

with col2:
    Annual_incom = st.number_input('Годовой доход', 0, 50000000, 500000)
    Loan_Amount = st.number_input('Сумма кредита', 0, 50000000, 100000)
    Loan_Duration = st.slider('Срок (лет)', 1, 20, 5)
    
    # Чтобы не плодить 4 поля, просим ввести общую стоимость активов
    total_assets = st.number_input('Общая стоимость активов', 0, 100000000, 0)

# Преобразование текста в числа
grad_s = 0 if grad == 'Graduate' else 1
emp_s = 1 if self_emp == 'Yes' else 0

if st.button("🚀 Рассчитать результат"):
    # ТЕ САМЫЕ 11 КОЛОНОК, КОТОРЫЕ ЖДЕТ СКЕЙЛЕР
    cols = [
        'no_of_dependents', 'education', 'self_employed', 'income_annum', 
        'loan_amount', 'loan_term', 'cibil_score', 
        'residential_assets_value', 'commercial_assets_value', 
        'luxury_assets_value', 'bank_asset_value'
    ]
    
    # Мы распределяем общие активы по одной колонке, а остальные заполняем нулями
    # Главное — чтобы их было 11 в правильном порядке!
    input_values = [
        no_of_dep, grad_s, emp_s, Annual_incom, 
        Loan_Amount, Loan_Duration, cibil,
        total_assets, 0, 0, 0  # 8, 9, 10, 11 колонки
    ]
    
    input_df = pd.DataFrame([input_values], columns=cols)
    
    # Масштабирование (теперь не упадет, так как колонок 11)
    if scaler:
        input_df = scaler.transform(input_df)
    
    # Предсказание
    prediction = model.predict(input_df)
    
    st.divider()
    if prediction[0] == 1:
        st.balloons()
        st.success('✅ Поздравляем! Кредит ОДОБРЕН.')
    else:
        st.error('❌ К сожалению, в кредите ОТКАЗАНО.')