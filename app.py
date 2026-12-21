import joblib
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu

st.set_page_config(page_title="Berat Keledai", page_icon="🫏", layout="wide")
URL = "https://media.githubusercontent.com/media/DS-100/textbook/refs/heads/master/content/datasets/donkeys.csv"
AGE = ["<2", "2-5", "5-10", "10-15", "15-20", ">20"]

@st.cache_data
def load_data():
    return pd.read_csv(URL)

@st.cache_resource
def load_model():
    return joblib.load("donkey_model.joblib")

raw, bundle = load_data(), load_model()
data = raw.drop(columns="WeightAlt").dropna()
clean = data[data.BCS.between(1.5, 4) & (data.Weight >= 40)]

with st.sidebar:
    menu = option_menu("Menu KDD", ["Beranda", "Selection", "Preprocessing", "Transformation",
                                    "Data Mining", "Evaluation", "Prediksi"],
                       icons=["house", "table", "funnel", "shuffle", "cpu", "bar-chart", "calculator"])

st.title(menu)
if menu == "Beranda":
    st.write("Prediksi berat keledai (kg) dari ukuran tubuhnya dengan tahapan KDD.")
    st.metric("Model terpilih", bundle["name"])
elif menu == "Selection":
    st.write(f"{len(raw)} baris. Target: Weight. WeightAlt tidak dipakai.")
    st.dataframe(raw)
elif menu == "Preprocessing":
    st.write(f"Buang BCS ekstrem dan berat < 40 kg: {len(data)} → {len(clean)} baris.")
    st.dataframe(clean.describe())
    col = st.selectbox("Hubungan dengan Weight", ["Length", "Girth", "Height", "BCS"])
    st.scatter_chart(clean, x=col, y="Weight")
elif menu == "Transformation":
    st.write("Age: ordinal. Sex: one-hot. BCS, Length, Girth, Height: standardisasi. Split 80:20.")
    prep = bundle["model"].named_steps["prep"]
    X = clean[["BCS", "Length", "Girth", "Height", "Age", "Sex"]]
    st.dataframe(pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out()))
elif menu == "Data Mining":
    st.write("MAE cross-validation 5-fold (makin kecil makin baik)")
    st.bar_chart(bundle["cv"])
    st.dataframe(bundle["cv"].rename("MAE"))
elif menu == "Evaluation":
    for c, (k, v) in zip(st.columns(3), bundle["metrics"].items()):
        c.metric(k, f"{v:.2f}")
    st.scatter_chart(bundle["result"], x="Aktual", y="Prediksi")
else:
    a, b = st.columns(2)
    values = {}
    for col, box in zip(["BCS", "Length", "Girth", "Height"], [a, b, a, b]):
        s = clean[col]
        values[col] = box.number_input(col, float(s.min()), float(s.max()), float(s.median()),
                                       0.5 if col == "BCS" else 1.0)
    values["Age"] = a.selectbox("Umur (tahun)", AGE, index=3)
    values["Sex"] = b.selectbox("Jenis kelamin", sorted(clean.Sex.unique()))
    if st.button("Prediksi", type="primary"):
        kg = bundle["model"].predict(pd.DataFrame([values]))[0]
        st.success(f"Perkiraan berat: {kg:.1f} kg")
