"""Model sistem dinamik kunjungan wisman ke Indonesia (modul inti)."""
import io
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

START = pd.Timestamp("2018-01-01")
NAMA_PARAM = ["alpha", "beta", "delta", "rho", "kappa", "K", "P0", "eps"]
P_AWAL = [0.05, 0.50, 0.10, 0.05, 0.15, 20.0, 5.0, 0.5]
BATAS_BAWAH = [1e-3, 0.02, 0.0, 0.002, 0.01, 2.0, 0.5, 0.0]
BATAS_ATAS = [2.0, 3.0, 2.0, 0.5, 1.0, 80.0, 40.0, 2.0]

# DATA DEMO (total tahunan, juta orang, dibagi rata per bulan). Hanya untuk uji kode.
_DEMO = {2018: 15.81, 2019: 16.11, 2020: 4.02, 2021: 1.56, 2022: 5.89, 2023: 11.68, 2024: 13.89}


def data_demo():
    rows = [(pd.Timestamp(y, m, 1), v / 12) for y, v in _DEMO.items() for m in range(1, 13)]
    return pd.DataFrame(rows, columns=["tanggal", "wisman_juta"])


_BULAN = {"januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6, "juli": 7,
          "agustus": 8, "september": 9, "oktober": 10, "november": 11, "desember": 12,
          "january": 1, "february": 2, "march": 3, "may": 5, "june": 6, "july": 7,
          "august": 8, "october": 10, "december": 12, "pebruari": 2, "nopember": 11}


def _konversi_pintu_masuk(raw):
    """Format data.go.id: kolom Pintu Masuk, tahun, turtahun (bulan), data.
    Jika ada baris total (Indonesia/Total/Jumlah) dipakai itu, jika tidak semua pintu dijumlah."""
    raw.columns = [c.strip().lower() for c in raw.columns]
    raw["data"] = pd.to_numeric(raw["data"].astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")
    raw["bulan"] = raw["turtahun"].astype(str).str.strip().str.lower().map(_BULAN)
    raw = raw.dropna(subset=["bulan", "data"])
    pm = raw["pintu masuk"].astype(str).str.strip().str.lower()
    total = raw[pm.isin(["indonesia", "total", "jumlah", "jumlah total"])]
    base = total if len(total) else raw
    g = base.groupby(["tahun", "bulan"], as_index=False)["data"].sum()
    g["tanggal"] = pd.to_datetime(dict(year=g.tahun.astype(int), month=g.bulan.astype(int), day=1))
    return g.rename(columns={"data": "wisman"})[["tanggal", "wisman"]]


def muat_data(sumber=None):
    """sumber: CSV format sederhana (tanggal, wisman) ATAU CSV data.go.id (Pintu Masuk, tahun, turtahun, data).
    Mengembalikan (DataFrame, is_demo)."""
    if sumber is None:
        return data_demo(), True
    if isinstance(sumber, (list, tuple)):          # beberapa file (mis. satu per tahun)
        raw = pd.concat([pd.read_csv(f, sep=None, engine="python") for f in sumber], ignore_index=True)
    else:
        raw = pd.read_csv(sumber, sep=None, engine="python")
    raw.columns = [c.strip() for c in raw.columns]
    kolom = [c.lower() for c in raw.columns]
    if "turtahun" in kolom:
        df = _konversi_pintu_masuk(raw)
    else:
        raw.columns = kolom
        df = raw[["tanggal", "wisman"]].copy()
        df["tanggal"] = pd.to_datetime(df["tanggal"])
    df["wisman_juta"] = df["wisman"] / 1e6
    df = df[df.tanggal >= START].sort_values("tanggal").reset_index(drop=True)
    return df[["tanggal", "wisman_juta"]], False


def idx(s):
    s = pd.Timestamp(s)
    return (s.year - START.year) * 12 + s.month - START.month


def keparahan(T):
    s = np.zeros(T)
    s[idx("2020-03"):idx("2021-07")] = 1.0
    d, e = idx("2021-07"), idx("2022-04")
    s[d:e] = np.linspace(1, 0, e - d)
    return s


def pintu_masuk(T, geser=0):
    b = np.ones(T)
    b[idx("2020-04"):idx("2021-10")] = 0.02
    a = max(idx("2021-10") + geser, idx("2020-04"))
    z = max(idx("2022-07") + geser, a + 1)
    b[a:z] = np.linspace(0.02, 1, z - a)
    b[z:] = 1.0
    return b


def simulasi(p, T, promo=1.0, geser=0, dt=0.25):
    alpha, beta, delta, rho, kappa, K, P0, eps = p
    S, B = keparahan(T), pintu_masuk(T, geser)
    promo = np.broadcast_to(promo, (T,))
    P, C = P0, 1.0
    kedatangan, Ps, Cs = np.zeros(T), np.zeros(T), np.zeros(T)
    for i in range(T):
        tot = 0.0
        for _ in range(int(1 / dt)):
            masuk = alpha * (1 + eps * (promo[i] - 1)) * C * max(K - P, 0)
            datang = beta * B[i] * P
            P += dt * (masuk - datang - delta * P)
            C += dt * (rho * (1 - C) - kappa * S[i] * C)
            tot += dt * datang
        kedatangan[i], Ps[i], Cs[i] = tot, P, C
    return kedatangan, Ps, Cs


def kalibrasi(y, split):
    T = len(y)
    res = least_squares(lambda p: simulasi(p, T)[0][:split] - y[:split], P_AWAL,
                        bounds=(BATAS_BAWAH, BATAS_ATAS))
    return res.x


def mape(a, f):
    m = a > 0.05
    return float(np.mean(np.abs((a[m] - f[m]) / a[m])) * 100)


def rmse(a, f):
    return float(np.sqrt(np.mean((a - f) ** 2)))


def skenario(par, T, naik_promo=1.5, geser=-6, mulai_promo="2022-01"):
    pr = np.ones(T)
    pr[idx(mulai_promo):] = naik_promo
    return {
        "Baseline": simulasi(par, T)[0],
        "Promosi": simulasi(par, T, promo=pr)[0],
        "Pembukaan lebih cepat": simulasi(par, T, geser=geser)[0],
        "Kombinasi": simulasi(par, T, promo=pr, geser=geser)[0],
    }


# ---------- MODE TAHUNAN (jika data bulanan tidak tersedia) ----------
# Total tahunan wisman (juta), semua pintu masuk. Sumber: BPS via Kemenpar/Bank Indonesia,
# dikompilasi di globaltourismstatistics.com (dibaca Nov 2026). 2022 dan 2024 = angka revisi.
# 2018 (15.81) belum diverifikasi di sumber itu: cek ulang ke BPS. 2025 = sementara (provisional).
TAHUNAN = {2018: 15.81, 2019: 16.11, 2020: 4.02, 2021: 1.56, 2022: 5.89,
           2023: 11.68, 2024: 13.89, 2025: 15.39}
K_TETAP, EPS_TETAP = 30.0, 0.5


def _agregat_tahunan(arr, tahun):
    return np.array([arr[(t - 2018) * 12:(t - 2017) * 12].sum() for t in tahun])


def kalibrasi_tahunan(data=None, tahun_uji=(2024, 2025)):
    """Kalibrasi 6 parameter (K dan eps dikunci) ke total tahunan. Latih semua tahun di luar tahun_uji."""
    data = data or TAHUNAN
    tahun = sorted(data); y = np.array([data[t] for t in tahun]); T = len(tahun) * 12
    latih = np.array([t not in tahun_uji for t in tahun])

    def lengkap(q):
        a, b, d, r, k, p0 = q
        return [a, b, d, r, k, K_TETAP, p0, EPS_TETAP]

    def resid(q):
        return (_agregat_tahunan(simulasi(lengkap(q), T)[0], tahun) - y)[latih]

    lb = [1e-3, 0.02, 0.0, 0.002, 0.01, 0.5]; ub = [2.0, 3.0, 2.0, 0.5, 1.0, 40.0]
    res = least_squares(resid, [0.05, 0.5, 0.1, 0.05, 0.15, 5.0], bounds=(lb, ub))
    par = lengkap(res.x)
    sim_bulanan = simulasi(par, T)[0]
    sim_thn = _agregat_tahunan(sim_bulanan, tahun)
    return dict(par=par, tahun=tahun, y=y, sim_thn=sim_thn, sim_bulanan=sim_bulanan, T=T, latih=latih)
