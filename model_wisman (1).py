# Colab: upload wisman_model.py, lalu jalankan per sel (# %%).
# Jika ada file wisman_*.csv (data bulanan BPS) -> mode bulanan. Jika tidak -> mode tahunan.
# %% 1. Import
import glob, pandas as pd, numpy as np, matplotlib.pyplot as plt
import wisman_model as wm
files = sorted(glob.glob("wisman_*.csv"))
print("File CSV bulanan:", files if files else "tidak ada -> MODE TAHUNAN")

# %% 2. Kalibrasi dan validasi
if files:                                     # MODE BULANAN
    df, _ = wm.muat_data(files); y = df.wisman_juta.values; T = len(y)
    split = wm.idx("2023-01"); par = wm.kalibrasi(y, split)
    sim = wm.simulasi(par, T)[0]; tanggal = df.tanggal
    print(f"Latih MAPE={wm.mape(y[:split], sim[:split]):.1f}%  Uji MAPE={wm.mape(y[split:], sim[split:]):.1f}%")
else:                                         # MODE TAHUNAN (latih 2018-2023, uji 2024-2025)
    r = wm.kalibrasi_tahunan(); par, T = r["par"], r["T"]; sim = r["sim_bulanan"]
    tab = pd.DataFrame({"tahun": r["tahun"], "data": r["y"], "model": r["sim_thn"].round(2),
                        "set": np.where(r["latih"], "latih", "uji")})
    tab["galat_%"] = ((tab.model - tab.data).abs() / tab.data * 100).round(1)
    print(tab)
    for s in ("latih", "uji"):
        m = tab.set == s
        print(s, f"MAPE={tab.loc[m,'galat_%'].mean():.1f}%  RMSE={np.sqrt(((tab.model-tab.data)[m]**2).mean()):.3f} juta")
    tanggal = pd.date_range(wm.START, periods=T, freq="MS")
print(pd.Series(par, index=wm.NAMA_PARAM).round(4))

# %% 3. Skenario pemulihan
sk = wm.skenario(par, T)
mulai = wm.idx("2020-03")
print(pd.Series({k: v[mulai:].sum() for k, v in sk.items()}).round(2))

# %% 4. Grafik
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
if files: ax[0].plot(tanggal, y, "k.", label="Data")
else:     ax[0].bar(pd.to_datetime([f"{t}-07-01" for t in r["tahun"]]), r["y"]/12, width=300, alpha=.3, label="Data (rata2 bulanan)")
ax[0].plot(tanggal, sim, label="Model"); ax[0].legend(); ax[0].set_title("Kalibrasi")
for k, v in sk.items(): ax[1].plot(tanggal, v, label=k)
ax[1].legend(); ax[1].set_title("Skenario"); plt.tight_layout(); plt.show()
