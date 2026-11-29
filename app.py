import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import wisman_model as wm

st.set_page_config(page_title="Simulasi Wisman Indonesia", layout="wide")
st.title("Simulasi Sistem Dinamik Kunjungan Wisatawan Mancanegara ke Indonesia")
st.caption("Keruntuhan pandemi dan skenario pemulihan (model 3 stock: minat, citra, kedatangan)")

with st.sidebar:
    st.header("Data")
    up = st.file_uploader("Upload CSV BPS (kolom: tanggal, wisman)", type="csv")
    st.header("Skenario")
    naik = st.slider("Kenaikan promosi (x baseline)", 1.0, 3.0, 1.5, 0.1)
    geser = st.slider("Percepatan pembukaan pintu masuk (bulan)", 0, 12, 6)
    if up is not None:
        split_thn = st.selectbox("Mulai data uji (validasi)", [2022, 2023, 2024], index=1)
    else:
        split_thn = 2024
        st.caption("Mode tahunan: data uji tetap 2024-2025.")

tahunan = up is None
if tahunan:
    st.info("Mode tahunan: kalibrasi ke total tahunan 2018-2025 (latih 2018-2023, uji 2024-2025). "
            "Upload CSV bulanan BPS di sidebar untuk mode bulanan.")

    @st.cache_data(show_spinner="Kalibrasi parameter...")
    def jalankan_thn():
        return wm.kalibrasi_tahunan()

    r = jalankan_thn()
    par, T, sim = r["par"], r["T"], r["sim_bulanan"]
    tgl = pd.date_range(wm.START, periods=T, freq="MS")
    df = pd.DataFrame({"tanggal": tgl})
    err = np.abs(r["sim_thn"] - r["y"]) / r["y"] * 100
    c1, c2 = st.columns(2)
    c1.metric("MAPE tahunan (latih)", f"{err[r['latih']].mean():.1f}%")
    c2.metric("MAPE tahunan (uji)", f"{err[~r['latih']].mean():.1f}%")
    y = None
    P, C = wm.simulasi(par, T)[1:]
    split = 0
else:
    df, demo = wm.muat_data(up)
    y = df.wisman_juta.values
    T = len(y)
    split = min(wm.idx(f"{split_thn}-01") - wm.idx(df.tanggal.iloc[0]), T - 1)

    @st.cache_data(show_spinner="Kalibrasi parameter...")
    def jalankan(y_tuple, split):
        return wm.kalibrasi(np.array(y_tuple), split)

    par = jalankan(tuple(y), split)
    sim, P, C = wm.simulasi(par, T)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAPE latih", f"{wm.mape(y[:split], sim[:split]):.1f}%")
    c2.metric("MAPE uji", f"{wm.mape(y[split:], sim[split:]):.1f}%")
    c3.metric("RMSE latih (juta)", f"{wm.rmse(y[:split], sim[:split]):.3f}")
    c4.metric("RMSE uji (juta)", f"{wm.rmse(y[split:], sim[split:]):.3f}")

tab1, tab2, tab3 = st.tabs(["Kalibrasi dan validasi", "Skenario pemulihan", "Parameter"])

with tab1:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    if y is not None:
        ax.plot(df.tanggal, y, "k.", label="Data")
        ax.axvline(df.tanggal.iloc[split], ls="--", c="gray")
    else:
        ax.bar(pd.to_datetime([f"{t}-07-01" for t in r["tahun"]]), r["y"] / 12, width=300, alpha=.3, label="Data (rata-rata bulanan)")
    ax.plot(df.tanggal, sim, label="Model")
    ax.set_ylabel("Juta wisman per bulan"); ax.legend()
    st.pyplot(fig)
    fig2, ax2 = plt.subplots(figsize=(9, 2.8))
    ax2.plot(df.tanggal, C, label="Citra destinasi (C)")
    ax2.plot(df.tanggal, wm.pintu_masuk(T), label="Keterbukaan pintu masuk (B)")
    ax2.legend(); st.pyplot(fig2)

with tab2:
    sk = wm.skenario(par, T, naik_promo=naik, geser=-geser)
    fig3, ax3 = plt.subplots(figsize=(9, 3.8))
    for k, v in sk.items():
        ax3.plot(df.tanggal, v, label=k)
    ax3.set_ylabel("Juta wisman per bulan"); ax3.legend()
    st.pyplot(fig3)
    mulai = wm.idx("2020-03")
    tot = pd.Series({k: v[mulai:].sum() for k, v in sk.items()}, name="Total Mar-2020 s.d. akhir (juta)")
    tab = tot.to_frame()
    tab["Selisih vs baseline"] = tab.iloc[:, 0] - tab.loc["Baseline"].iloc[0]
    st.dataframe(tab.round(2))

with tab3:
    st.dataframe(pd.Series(par, index=wm.NAMA_PARAM, name="nilai").round(4))
    st.write("Parameter yang menyentuh batas bawah/atas menandakan identifikasi lemah; bahas di bagian keterbatasan artikel.")
