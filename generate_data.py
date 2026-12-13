import numpy as np
import pandas as pd

np.random.seed(42)
n = 300

nims = [f"130122{str(i).zfill(4)}" for i in range(1, n + 1)]
first_names = ["Ahmad", "Muhammad", "Siti", "Nurul", "Dewi", "Rizki", "Fajar", "Putri", "Dian", "Reza", "Andi", "Surya", "Intan", "Budi", "Sari", "Bayu", "Ayu", "Dimas", "Fitri", "Eko"]
last_names = ["Pratama", "Hidayat", "Wijaya", "Santoso", "Lestari", "Kusuma", "Nugroho", "Rahmawati", "Utami", "Saputra", "Rahman", "Fauzi", "Hasan", "Permana", "Wahyudi"]

names = [f"{np.random.choice(first_names)} {np.random.choice(last_names)}" for _ in range(n)]
semesters = np.random.choice([2, 4, 6, 8], size=n, p=[0.2, 0.3, 0.3, 0.2])

status_beasiswa_lain = np.random.choice(["Ya", "Tidak"], size=n, p=[0.1, 0.9])
status_darurat = np.random.choice(["Ya", "Tidak"], size=n, p=[0.15, 0.85])
status_validasi_survei = np.random.choice(["Valid", "Menunggu", "Ditolak"], size=n, p=[0.80, 0.12, 0.08])

tautan_bukti_gaji = [f"https://drive.google.com/file/d/slip_gaji_{nim}/view" for nim in nims]
tautan_foto_rumah = [f"https://drive.google.com/file/d/foto_rumah_{nim}/view" for nim in nims]

penghasilan_ortu = np.random.randint(5, 80, size=n) * 100000
jumlah_tanggungan = np.random.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.1, 0.3, 0.3, 0.15, 0.1, 0.05])
skor_aset_rumah = np.random.randint(20, 95, size=n)
skor_kondisi_khusus = np.random.choice([0, 25, 50, 75, 100], size=n, p=[0.5, 0.2, 0.15, 0.10, 0.05])
ipk = np.round(np.random.uniform(2.70, 3.95, size=n), 2)

df = pd.DataFrame({
    "nim": nims,
    "nama_mahasiswa": names,
    "semester": semesters,
    "status_beasiswa_lain": status_beasiswa_lain,
    "status_darurat": status_darurat,
    "status_validasi_survei": status_validasi_survei,
    "tautan_bukti_gaji": tautan_bukti_gaji,
    "tautan_foto_rumah": tautan_foto_rumah,
    "penghasilan_ortu": penghasilan_ortu,
    "jumlah_tanggungan": jumlah_tanggungan,
    "skor_aset_rumah": skor_aset_rumah,
    "skor_kondisi_khusus": skor_kondisi_khusus,
    "ipk": ipk
})

df.to_csv("dataset_dummy_bantuan_ukt_himatif_300.csv", index=False)
print("Dataset created successfully with", len(df), "rows.")
