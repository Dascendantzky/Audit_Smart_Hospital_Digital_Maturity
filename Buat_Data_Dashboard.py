import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("dataset_smart_hospital_final_clean.csv")
print(f"Dataset dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")

# 1. Tabel Data Utama per Rumah Sakit

wilayah_map = {
    "Aceh": "Sumatera", "Sumatera Utara": "Sumatera", "Sumatera Barat": "Sumatera",
    "Riau": "Sumatera", "Kepulauan Riau": "Sumatera", "Jambi": "Sumatera",
    "Bengkulu": "Sumatera", "Sumatera Selatan": "Sumatera", "Bangka Belitung": "Sumatera",
    "Lampung": "Sumatera",
    "DKI Jakarta": "Jawa-Bali", "Jawa Barat": "Jawa-Bali", "Banten": "Jawa-Bali",
    "Jawa Tengah": "Jawa-Bali", "DI Yogyakarta": "Jawa-Bali", "Jawa Timur": "Jawa-Bali",
    "Bali": "Jawa-Bali",
    "Kalimantan Barat": "Kalimantan", "Kalimantan Tengah": "Kalimantan",
    "Kalimantan Selatan": "Kalimantan", "Kalimantan Timur": "Kalimantan",
    "Kalimantan Utara": "Kalimantan",
    "Sulawesi Utara": "Sulawesi", "Sulawesi Tengah": "Sulawesi", "Sulawesi Selatan": "Sulawesi",
    "Sulawesi Tenggara": "Sulawesi", "Sulawesi Barat": "Sulawesi", "Gorontalo": "Sulawesi",
    "Nusa Tenggara Barat": "Nusa Tenggara", "Nusa Tenggara Timur": "Nusa Tenggara",
    "Maluku": "Maluku-Papua", "Maluku Utara": "Maluku-Papua", "Papua": "Maluku-Papua",
    "Papua Barat": "Maluku-Papua", "Papua Tengah": "Maluku-Papua",}
df["wilayah"] = df["provinsi"].map(wilayah_map)

fitur_cluster = [
    "skor_kematangan_digital",
    "tingkat_keterisian_tempat_tidur_persen",
    "rata_rata_waktu_respons_rujukan_menit",]

df_cluster_input = df.copy()

for col in fitur_cluster:
    df_cluster_input[col] = df_cluster_input.groupby("kelas_rumah_sakit")[col] \
        .transform(lambda x: x.fillna(x.median()))

X_scaled = StandardScaler().fit_transform(df_cluster_input[fitur_cluster])
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)


profil_sementara = df.groupby("cluster")[fitur_cluster].mean()
skor_rank = profil_sementara["skor_kematangan_digital"].rank()
respons_rank = profil_sementara["rata_rata_waktu_respons_rujukan_menit"].rank(ascending=False)
cluster_prioritas = (skor_rank + respons_rank).idxmin()         
cluster_prima = profil_sementara["skor_kematangan_digital"].idxmax()

label_map = {}
for c in profil_sementara.index:
    if c == cluster_prioritas:
        label_map[c] = "Digital Tertinggal & Respons Lambat"
    elif c == cluster_prima:
        label_map[c] = "Prima Digital & Efisien"
    else:
        label_map[c] = "Beban BOR Tinggi, Digital Menengah"

df["cluster_label"] = df["cluster"].map(label_map)
df["is_klaster_prioritas"] = df["cluster"] == cluster_prioritas

df["kelompok_skor_digital"] = np.where(
    df["skor_kematangan_digital"] >= df["skor_kematangan_digital"].median(),
    "Skor Tinggi", "Skor Rendah")

df["ada_anomali"] = df[["anomali_los", "anomali_bor", "anomali_respons"]].any(axis=1)

df_dashboard = df.drop(columns=["anomali_los", "anomali_bor", "anomali_respons"]).copy()
df_dashboard = df_dashboard.rename(columns={
    "tingkat_keterisian_tempat_tidur_persen": "bor_persen",
    "rata_rata_lama_rawat_hari": "los_hari",
    "rata_rata_waktu_respons_rujukan_menit": "waktu_respons_menit",
    "kunjungan_telemedicine_per_bulan": "telemedicine_per_bulan",
})

df_dashboard.to_csv("data_utama_per_rs.csv", index=False)
print(f"[1] data_utama_per_rs.csv -> {df_dashboard.shape[0]} baris, {df_dashboard.shape[1]} kolom")

# 2. Tabel Profil Klaster

df_main = pd.read_csv("data_utama_per_rs.csv")

profil_cluster = df_main.groupby(["cluster", "cluster_label"]).agg(
    jumlah_rs=("id_rumah_sakit", "count"),
    rata_skor_digital=("skor_kematangan_digital", "mean"),
    rata_bor=("bor_persen", "mean"),
    rata_waktu_respons=("waktu_respons_menit", "mean"),
    rata_anggaran_it=("anggaran_it_tahunan_juta_rupiah", "mean"),
    rata_telemedicine=("telemedicine_per_bulan", "mean"),
).round(2).reset_index()

profil_cluster["persen_dari_total"] = (
    profil_cluster["jumlah_rs"] / profil_cluster["jumlah_rs"].sum() * 100
).round(1)

profil_cluster.to_csv("data_profil_klaster.csv", index=False)
print(f"[2] data_profil_klaster.csv -> {profil_cluster.shape[0]} baris")

# 3. Matriks Korelasi

kolom_untuk_korelasi = [
    "skor_kematangan_digital", "anggaran_it_tahunan_juta_rupiah", "jumlah_staf_it",
    "jumlah_perangkat_iot", "telemedicine_per_bulan", "bor_persen", "los_hari", "waktu_respons_menit",]

matriks_korelasi = df_main[kolom_untuk_korelasi].corr().round(3)

korelasi_long = matriks_korelasi.reset_index().melt(
    id_vars="index", var_name="variabel_2", value_name="korelasi"
).rename(columns={"index": "variabel_1"})

korelasi_long.to_csv("data_matriks_korelasi.csv", index=False)
print(f"[3] data_matriks_korelasi.csv -> {korelasi_long.shape[0]} baris (format long)")

print("\nSelesai. 3 file CSV siap diimpor ke Looker Studio")
