import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parent
TRAIN_URL = ("https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv")

@st.cache_resource
def load_model():
    with (ROOT / "ridge_model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_train():
    data = pd.read_csv(TRAIN_URL)
    features = data.columns.drop("selling_price")
    data = data.drop_duplicates(subset=features).copy()
    for col in ["mileage", "engine", "max_power"]:
        data[col] = pd.to_numeric(data[col].str.split().str[0], errors="coerce")
    data = data.fillna(data.median(numeric_only=True))
    data[["engine", "seats"]] = data[["engine", "seats"]].astype(int)
    return data.drop(columns="torque")


def show_prediction(saved):
    st.header("Прогноз цены автомобиля")
    with st.form("car"):
        left, right = st.columns(2)
        with left:
            year = st.slider("Год выпуска", 1983, 2020, 2014)
            distance = st.number_input("Пробег, км", min_value=0, value=70000)
            engine = st.number_input("Объём двигателя, см³", min_value=1, value=1248)
            power = st.number_input("Мощность, bhp", min_value=0.0, value=81.86)
            mileage = st.number_input("Пробег на единицу топлива, км/л или км/кг",
                                      min_value=0.0, value=19.37)
        with right:
            fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "LPG", "CNG"])
            gearbox = st.selectbox("Коробка передач", ["Manual", "Automatic"])
            seats = st.selectbox("Число мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
            seller = st.selectbox("Тип продавца", ["Individual", "Dealer", "Trustmark Dealer"])
            owner = st.selectbox("Категория владельца", [
                "First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner",
                "Test Drive Car",
            ])
        submitted = st.form_submit_button("Рассчитать цену")

    if submitted:
        car = pd.DataFrame([{
            "year": year, "km_driven": distance, "engine": engine, "max_power": power,
            "mileage": mileage, "fuel": fuel, "transmission": gearbox, "seats": seats,
            "seller_type": seller, "owner": owner,
        }])
        encoded = pd.get_dummies(car, columns=saved["cat_cols"], dtype=int)
        encoded = encoded.reindex(columns=saved["columns"], fill_value=0)
        price = saved["model"].predict(encoded)[0]
        st.metric("Прогноз цены", f"{price:,.0f} у.е.".replace(",", " "))
        if price <= 0:
            st.warning("Для этих характеристик модель дала нереалистичную цену")


def show_eda():
    st.header("Анализ обучающей выборки")
    data = load_train()
    st.caption(f"После удаления дубликатов по признакам осталось {len(data)} автомобилей")
    st.subheader("Распределение цен")
    bins = st.slider("Число интервалов", 10, 80, 40, step=5)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.3)
    ax.hist(data["selling_price"] / 1_000_000, bins=bins, color="#336b84")
    ax.set(xlabel="Цена, млн у.е.", ylabel="Количество автомобилей")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Цена и категория владельца")
    fig, ax = plt.subplots()
    sns.boxplot(data=data, x="owner", y="selling_price", ax=ax)
    ax.set_yscale("log")
    ax.set_ylabel("selling_price, у.е.")
    ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Корреляции числовых признаков")
    fig, ax = plt.subplots()
    sns.heatmap(data.corr(numeric_only=True), annot=True, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_weights(saved):
    st.header("Коэффициенты Ridge")
    weights = pd.Series(saved["model"].coef_, index=saved["columns"]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(weights) + 1))
    colors = ["#ae573c" if value < 0 else "#336b84" for value in weights]
    ax.barh(weights.index, weights, color=colors)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Изменение прогноза цены, у.е.")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Ridge обучалась без масштабирования. При прочих равных коэффициент показывает, "
           "как изменится прогноз при увеличении признака на 1, а для категории – "
           "разницу в цене относительно базовой категории.")


st.set_page_config(page_title="Стоимость автомобиля")
st.title("Стоимость автомобиля")
section = st.sidebar.radio("Раздел", ["Прогноз цены", "Анализ данных", "Коэффициенты Ridge"])
if section == "Анализ данных":
    show_eda()
else:
    saved = load_model()
    if section == "Прогноз цены":
        show_prediction(saved)
    else:
        show_weights(saved)