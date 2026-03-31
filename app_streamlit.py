# Mengimpor library yang dibutuhkan
import streamlit as st          # Library untuk membuat web app data science
import pandas as pd             # Library untuk mengelola data dalam bentuk tabel (DataFrame)
import joblib                   # Digunakan untuk load model machine learning yang sudah disimpan

# Mengatur konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Prediksi Ketersediaan Mobil",   # Judul tab pada browser
    page_icon="🚗",                       # Icon pada tab browser
    layout="wide"                         # Layout halaman lebar
)

# CSS custom untuk mengatur tampilan agar konten berada di tengah
st.markdown("""
<style>

.main .block-container{
    max-width: 900px;     /* Mengatur lebar maksimal konten */
    padding-top: 2rem;    /* Jarak dari atas */
    padding-bottom: 2rem; /* Jarak dari bawah */
    margin: auto;         /* Membuat konten berada di tengah */
}

.title {
    text-align:center;    /* Judul berada di tengah */
    font-size:45px;       /* Ukuran teks judul */
    font-weight:bold;     /* Membuat teks tebal */
    color:#ff4b4b;        /* Warna teks merah */
}

.subtitle{
    text-align:center;    /* Subjudul berada di tengah */
    font-size:18px;       /* Ukuran teks lebih kecil */
    color:gray;           /* Warna abu-abu */
}

</style>
""", unsafe_allow_html=True)

# Memuat model machine learning yang sudah dilatih sebelumnya
model_tree = joblib.load("model_tree.joblib")

# Menampilkan judul aplikasi menggunakan HTML + CSS
st.markdown('<p class="title">🚗 Car Status Prediction</p>', unsafe_allow_html=True)

# Menampilkan deskripsi aplikasi
st.markdown('<p class="subtitle">🤖 Machine Learning untuk memprediksi status mobil</p>', unsafe_allow_html=True)

# Membuat garis pemisah
st.divider()

# Dictionary untuk menghubungkan Brand mobil dengan Model mobil
# Tujuannya agar model mobil mengikuti brand yang dipilih
brand_model = {
    "Toyota": ["Camry", "RAV4", "Corolla"],
    "Tesla": ["Model 3", "Model S", "Model X"],
    "Nissan": ["Qashqai", "Altima", "Sunny"],
    "Hyundai": ["Sonata", "Elantra", "Tucson"],
    "BMW": ["3 Series", "5 Series", "X5"],
    "Mercedes": ["C-Class", "E-Class", "GLA"],
    "Kia": ["Sportage", "Cerato", "Seltos"]
}

# Membagi layout menjadi dua kolom agar tampilan lebih rapi
col1, col2 = st.columns(2)

# Kolom pertama untuk informasi umum mobil
with col1:

    st.subheader("🚘 Informasi Mobil")

    # Dropdown untuk memilih brand mobil
    brand = st.selectbox(
        "🏷️ Brand",
        list(brand_model.keys())
    )

    # Dropdown model mobil yang mengikuti brand yang dipilih
    model_car = st.selectbox(
        "🚗 Model",
        brand_model[brand]
    )

    # Slider untuk memilih tahun mobil
    year = st.slider(
        "📅 Year",
        2015,   # tahun minimum
        2025,   # tahun maksimum
        2022    # nilai default
    )

    # Dropdown untuk memilih warna mobil
    color = st.selectbox(
        "🎨 Color",
        ["Black","White","Silver","Red","Blue","Gray"]
    )

# Kolom kedua untuk spesifikasi mobil
with col2:

    st.subheader("⚙️ Spesifikasi")

    # Dropdown untuk memilih jenis mesin
    engine = st.selectbox(
        "⛽ Engine Type",
        ["Petrol","Diesel","Hybrid","Electric"]
    )

    # Dropdown untuk memilih jenis transmisi
    transmission = st.selectbox(
        "🔧 Transmission",
        ["Manual","Automatic"]
    )

    # Slider untuk memilih harga mobil
    price = st.slider(
        "💰 Price",
        min_value=15000.0,   # harga minimum
        max_value=100000.0,  # harga maksimum
        value=50000.0,       # nilai default
        step=1000.0          # interval perubahan harga
    )

    # Input angka untuk jumlah stok mobil
    stock = st.number_input(
        "📦 Quantity In Stock",
        min_value=0,
        value=3
    )

# Garis pemisah sebelum tombol prediksi
st.divider()

# Tombol untuk menjalankan prediksi
if st.button("🔮 Predict Car Status"):

    # Spinner loading ketika model sedang memproses prediksi
    with st.spinner("⏳ Model sedang memproses prediksi..."):

        # Membuat DataFrame dari input user
        # Format ini harus sama dengan format data saat training model
        data_baru = pd.DataFrame(
            [[brand,model_car,year,color,engine,transmission,price,stock]],
            columns=[
            "Brand","Model","Year","Color",
            "Engine_Type","Transmission",
            "Price","Quantity_In_Stock"]
        )

        # Menggunakan model machine learning untuk melakukan prediksi
        prediksi = model_tree.predict(data_baru)[0]

    # Menampilkan hasil prediksi dalam notifikasi sukses
    st.success(f"✅ Prediksi Status Mobil: **{prediksi}**")

    # Metric card untuk menampilkan hasil prediksi secara visual
    st.metric(
        label="📊 Prediction Result",
        value=prediksi
    )

    # Panel yang bisa dibuka untuk melihat detail data input
    with st.expander("📂 Lihat Detail Data Input"):
        st.dataframe(data_baru)

st.markdown(
"""
<div style='text-align:center; color:gray;'>
Dibuat oleh <b>Aden Bagus Susilo</b> | Machine Learning Klasifikasi
</div>
""",
unsafe_allow_html=True
)