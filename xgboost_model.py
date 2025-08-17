import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.io as pio
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.cluster import KMeans
from xgboost import XGBRegressor
sns.set_theme(style="whitegrid", font_scale=1.1, rc={"axes.facecolor": "white"})
# from google.colab import files
# uploaded = files.upload()

# 1. Load dataset dari Excel
df = pd.read_excel("tree cover loss in Indonesia.xlsx")

# 2. Bersihkan nama kolom
df.columns = df.columns.str.strip().str.replace('\n', '').str.replace('\r', '')

# 3. Ubah format wide → long berdasarkan tahun
df_long = df.melt(
    id_vars=["country", "subnational1", "subnational2", "area_ha", "extent_2000_ha", "extent_2010_ha", "gain_2000-2012_ha"],
    value_vars=[col for col in df.columns if col.startswith("tc_loss_ha_")],
    var_name="year",
    value_name="tree_loss_ha"
)

# 4. Ekstrak tahun dari nama kolom (misal: 'tc_loss_ha_2002' → 2002)
df_long["year"] = df_long["year"].str.extract(r'(\d+)$').astype(int)

# 5. Isi nilai kosong (jika ada)
df_long["tree_loss_ha"] = df_long["tree_loss_ha"].fillna(df_long["tree_loss_ha"].median())

# 6. Winsorization sederhana (menghindari outlier ekstrem)
def winsorize_iqr(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = np.clip(df[col], lower, upper)
    return df

df_long = winsorize_iqr(df_long, "tree_loss_ha")

# 7. Normalisasi (MinMaxScaler)
features = ["area_ha", "extent_2000_ha", "extent_2010_ha", "gain_2000-2012_ha", "tree_loss_ha"]
scaler = MinMaxScaler()
df_long[features] = scaler.fit_transform(df_long[features])

# 8. Simpan ke file CSV
df_long.to_csv("cleaned_tree_cover_loss.csv", index=False)
print("✅ Cleaned data saved as 'cleaned_tree_cover_loss.csv'")

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb

# 1. Load dataset
df = pd.read_excel("tree cover loss in Indonesia.xlsx")

# 2. Bersihkan nama kolom
df.columns = df.columns.str.strip().str.replace('\n', '').str.replace('\r', '')

# 3. Wide → Long
df_long = df.melt(
    id_vars=["country", "subnational1", "subnational2", "area_ha", "extent_2000_ha", "extent_2010_ha", "gain_2000-2012_ha"],
    value_vars=[col for col in df.columns if col.startswith("tc_loss_ha_")],
    var_name="year",
    value_name="tree_loss_ha"
)

# 4. Ekstrak tahun
df_long["year"] = df_long["year"].str.extract(r'(\d+)$').astype(int)

# 5. Isi NaN
df_long["tree_loss_ha"] = df_long["tree_loss_ha"].fillna(df_long["tree_loss_ha"].median())

# 6. Winsorize (handling outlier ekstrem)
def winsorize_iqr(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = np.clip(df[col], lower, upper)
    return df

df_long = winsorize_iqr(df_long, "tree_loss_ha")

# 7. Normalisasi
features = ["area_ha", "extent_2000_ha", "extent_2010_ha", "gain_2000-2012_ha", "tree_loss_ha"]
scaler = MinMaxScaler()
df_long[features] = scaler.fit_transform(df_long[features])

# 8. Model XGBoost
X = df_long[["year", "area_ha", "extent_2000_ha", "extent_2010_ha", "gain_2000-2012_ha"]]
y = df_long["tree_loss_ha"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

# 9. Evaluasi
y_pred = model.predict(X_test)
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Hitung metrik evaluasi
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Buat DataFrame evaluasi
evaluation_matrix = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE", "R² Score"],
    "Value": [mae, mse, rmse, r2]
})

print("Evaluation Matrix:")
print(evaluation_matrix)

# Buat heatmap (reshape ke bentuk 2D matrix)
eval_matrix_2d = evaluation_matrix.set_index("Metric").T

# Plot heatmap
plt.figure(figsize=(8, 2.5))
sns.heatmap(eval_matrix_2d, annot=True, fmt=".4f", cmap="YlGnBu", cbar=False, linewidths=0.5)

plt.title("Model Evaluation Metrics (XGBoost)", fontsize=14, pad=10)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# 10. Prediksi tahun 2025
df_2025 = df_long[df_long["year"] == 2023].copy()
df_2025["year"] = 2025
y_2025_pred = model.predict(df_2025[["year", "area_ha", "extent_2000_ha", "extent_2010_ha", "gain_2000-2012_ha"]])
df_2025["predicted_tree_loss_ha_2025"] = y_2025_pred

# 11. Simpan hasil prediksi
df_2025.to_csv("prediksi_tree_loss_2025.csv", index=False)
print(" Hasil prediksi tahun 2025 disimpan ke 'prediksi_tree_loss_2025.csv'")

# 12. Visualisasi evaluasi
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.5, color='aqua')
plt.plot([0, 1], [0, 1], '--', color='red')  # Garis ideal
plt.xlabel("Actual Tree Loss (Normalized)")
plt.ylabel("Predicted Tree Loss (Normalized)")
plt.title("Predicted vs Actual Tree Loss (XGBoost)")
plt.grid(True)
plt.show()

residuals = y_test - y_pred

plt.figure(figsize=(8,6))
plt.hist(residuals, bins=30, color='violet', edgecolor='black')
plt.title("Distribution of Residuals")
plt.xlabel("Residual (Actual - Predicted)")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()

# Ambil rata-rata prediksi per provinsi
prov_avg_2025 = df_2025.groupby("subnational1")["predicted_tree_loss_ha_2025"].mean().sort_values(ascending=False)

plt.figure(figsize=(10,8))
prov_avg_2025.plot(kind='barh', color='crimson')
plt.title("Predicted Tree Loss (2025) per Province (Avg Normalized)")
plt.xlabel("Predicted Tree Loss (Normalized)")
plt.ylabel("Province")
plt.gca().invert_yaxis()
plt.grid(True)
plt.tight_layout()
plt.show()

# ======================
# 1. Install dan import
# ======================
!pip install folium

import pandas as pd
import folium

# =========================
# 2. Load data kamu
# =========================
df = pd.read_csv("cleaned_tree_cover_loss.csv")

# Hitung total tree loss
total_loss = df["tree_loss_ha"].sum()

# =========================
# 3. Buat peta Indonesia
# =========================
# Titik tengah koordinat Indonesia: sekitar Jakarta
m = folium.Map(location=[-2.5, 118], zoom_start=5)

# Tambahkan keterangan Tree Loss
folium.Marker(
    location=[-2.5, 118],
    popup=f"Total Tree Cover Loss (ha): {total_loss:.2f}",
    icon=folium.Icon(color='green')
).add_to(m)

folium.TileLayer(
    tiles="https://earthengine.googleapis.com/v1alpha/projects/earthengine-legacy/maps/ef34ccf780bc10b9c1c03a7303e70bc0-893f6b5b9e644fcf8048008d61f6c1d2/tiles/{z}/{x}/{y}",
    attr="Global Forest Watch",
    name="Tree Cover Loss",
    overlay=True,
    control=True
).add_to(m)

# Tampilkan peta
m

from google.colab import files
uploaded = files.upload()

df['subnational1'].unique()

import json

with open("indonesia-province.json", "r") as f:
    geo = json.load(f)

prov_geojson = set([feature['properties']['Propinsi'].upper() for feature in geo['features']])
print(prov_geojson)

import pandas as pd
import folium
import json

# ==========================
# 1. Load Dataset CSV
# ==========================
df = pd.read_csv('cleaned_tree_cover_loss.csv')

# ==========================
# 2. Filter dan Agregasi Tahun
# ==========================
# Misalnya kita pilih tahun 2024
df_2021 = df[df['year'] == 2024]

# Hitung total kehilangan tutupan pohon per provinsi
tree_loss_per_prov = df_2021.groupby('subnational1')['tree_loss_ha'].sum().reset_index()

# ==========================
# 3. Mapping Nama Provinsi CSV ↔ GeoJSON
# ==========================
prov_mapping = {
    'Aceh': 'DI. ACEH',
    'Bali': 'BALI',
    'Bangka Belitung': 'BANGKA BELITUNG',
    'Banten': 'PROBANTEN',
    'Bengkulu': 'BENGKULU',
    'Gorontalo': 'GORONTALO',
    'Jakarta Raya': 'DKI JAKARTA',
    'Jambi': 'JAMBI',
    'Jawa Barat': 'JAWA BARAT',
    'Jawa Tengah': 'JAWA TENGAH',
    'Jawa Timur': 'JAWA TIMUR',
    'Kalimantan Barat': 'KALIMANTAN BARAT',
    'Kalimantan Selatan': 'KALIMANTAN SELATAN',
    'Kalimantan Tengah': 'KALIMANTAN TENGAH',
    'Kalimantan Timur': 'KALIMANTAN TIMUR',
    'Kalimantan Utara': 'KALIMANTAN TIMUR',
    'Kepulauan Riau': 'RIAU',
    'Lampung': 'LAMPUNG',
    'Maluku': 'MALUKU',
    'Maluku Utara': 'MALUKU UTARA',
    'Nusa Tenggara Barat': 'NUSATENGGARA BARAT',
    'Nusa Tenggara Timur': 'NUSA TENGGARA TIMUR',
    'Papua': 'IRIAN JAYA TENGAH',
    'Papua Barat': 'IRIAN JAYA BARAT',
    'Riau': 'RIAU',
    'Sulawesi Barat': 'SULAWESI SELATAN',
    'Sulawesi Selatan': 'SULAWESI SELATAN',
    'Sulawesi Tengah': 'SULAWESI TENGAH',
    'Sulawesi Tenggara': 'SULAWESI TENGGARA',
    'Sulawesi Utara': 'SULAWESI UTARA',
    'Sumatera Barat': 'SUMATERA BARAT',
    'Sumatera Selatan': 'SUMATERA SELATAN',
    'Sumatera Utara': 'SUMATERA UTARA',
    'Yogyakarta': 'DAERAH ISTIMEWA YOGYAKARTA',
}

# Ganti nama-nama provinsi agar sesuai GeoJSON
tree_loss_per_prov['subnational1'] = tree_loss_per_prov['subnational1'].replace(prov_mapping)

# ==========================
# 4. Load File GeoJSON
# ==========================
with open('indonesia-province.json', 'r', encoding='utf-8') as f:
    geojson_data = json.load(f)

# ==========================
# 5. Buat Peta Interaktif
# ==========================
# Lokasi tengah Indonesia
m = folium.Map(location=[-2.5, 118], zoom_start=5)

# Tambahkan layer choropleth
folium.Choropleth(
    geo_data=geojson_data,
    name='Tree Loss Choropleth',
    data=tree_loss_per_prov,
    columns=['subnational1', 'tree_loss_ha'],
    key_on='feature.properties.Propinsi',
    fill_color='YlOrRd',
    fill_opacity=0.7,
    line_opacity=0.2,
    legend_name='Deforestasi (ha)',
).add_to(m)

# Tambahkan kontrol layer
folium.LayerControl().add_to(m)

# Tampilkan peta
m

import pandas as pd
import folium
import json

# 1. Load Dataset CSV
df = pd.read_csv('cleaned_tree_cover_loss.csv')

# 2. Filter dan Agregasi Tahun
df_2021 = df[df['year'] == 2024]

# Provinsi Kalimantan saja
kalimantan_provinces = [
    'Kalimantan Barat',
    'Kalimantan Tengah',
    'Kalimantan Selatan',
    'Kalimantan Timur',
    'Kalimantan Utara'
]
df_2021_kalimantan = df_2021[df_2021['subnational1'].isin(kalimantan_provinces)]
tree_loss_per_prov = df_2021_kalimantan.groupby('subnational1')['tree_loss_ha'].sum().reset_index()

# 3. Mapping Nama Provinsi
prov_mapping = {
    'Kalimantan Barat': 'KALIMANTAN BARAT',
    'Kalimantan Selatan': 'KALIMANTAN SELATAN',
    'Kalimantan Tengah': 'KALIMANTAN TENGAH',
    'Kalimantan Timur': 'KALIMANTAN TIMUR',
    'Kalimantan Utara': 'KALIMANTAN TIMUR',  # Disamakan karena GeoJSON belum punya entry Kaltara
}
tree_loss_per_prov['subnational1'] = tree_loss_per_prov['subnational1'].replace(prov_mapping)

# 4. Load dan Filter GeoJSON
with open('indonesia-province.json', 'r', encoding='utf-8') as f:
    geojson_data = json.load(f)

geojson_data['features'] = [
    feature for feature in geojson_data['features']
    if feature['properties']['Propinsi'] in [
        'KALIMANTAN BARAT',
        'KALIMANTAN TENGAH',
        'KALIMANTAN SELATAN',
        'KALIMANTAN TIMUR'
    ]
]

# 5. Buat Peta
m = folium.Map(location=[-0.5, 113], zoom_start=6)

folium.Choropleth(
    geo_data=geojson_data,
    name='Tree Loss Choropleth',
    data=tree_loss_per_prov,
    columns=['subnational1', 'tree_loss_ha'],
    key_on='feature.properties.Propinsi',
    fill_color='YlOrRd',
    fill_opacity=0.7,
    line_opacity=0.2,
    legend_name='Deforestasi (ha)',
).add_to(m)

folium.LayerControl().add_to(m)
m