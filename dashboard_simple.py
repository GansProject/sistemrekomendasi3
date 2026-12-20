import ast
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

FITUR = ["acousticness", "danceability", "energy", "instrumentalness",
         "liveness", "speechiness", "valence", "loudness", "tempo"]
ROOT = Path(__file__).parent
DATA = next((p for p in (ROOT / "data" / "lagu_indo.csv", ROOT / "lagu_indo.csv") if p.exists()),
            ROOT / "data" / "lagu_indo.csv")

st.set_page_config(page_title="Dashboard Rekomendasi Musik", layout="wide")


def baca_genre(teks):
    try:
        return set(ast.literal_eval(teks))
    except (ValueError, SyntaxError, TypeError):
        return set()


@st.cache_data
def muat(path):
    df = pd.read_csv(path).dropna(subset=FITUR + ["artists"])
    df = df.drop_duplicates("artists").reset_index(drop=True)
    df["set_genre"] = df["genres"].apply(baca_genre)
    x = df[FITUR].to_numpy(float)
    std = x.std(axis=0)
    z = (x - x.mean(axis=0)) / np.where(std == 0, 1, std)
    return df, z


def rekomendasi(z, i, n, kandidat, q=None):
    """Content-based filtering: cosine similarity antara vektor fitur audio."""
    q = z[i] if q is None else q
    norma = np.linalg.norm(z, axis=1) * np.linalg.norm(q)
    skor = z @ q / np.where(norma == 0, 1, norma)
    idx = kandidat if i is None else kandidat[kandidat != i]
    idx = idx[np.argsort(-skor[idx], kind="stable")][:n]
    return idx, skor[idx]


def cocok_genre(df, i, idx):
    """Persentase rekomendasi yang punya minimal 1 genre sama."""
    asal = df.at[i, "set_genre"] - {"indonesian"}
    if not asal or len(idx) == 0:
        return np.nan
    return 100 * np.mean([bool(asal & df.at[j, "set_genre"]) for j in idx])


st.markdown("""<style>
.stApp{background:#121212}
[data-testid="stSidebar"]{background:#000}
.block-container{padding-top:3.5rem;max-width:1300px}
.kartu{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:12px 0 20px}
.kartu div{background:#1e1e1e;border-radius:12px;padding:16px}
.kartu span,.sub{color:#b3b3b3;font-size:13px}
.kartu b{display:block;font-size:28px;color:#fff}
.baris{display:flex;align-items:center;gap:12px;background:#1e1e1e;border-radius:8px;padding:10px 14px;margin-bottom:6px}
.nama{flex:1;min-width:0;color:#fff}
.bar{width:28%;height:6px;background:#333;border-radius:3px;overflow:hidden}
.bar i{display:block;height:100%;background:#1DB954}
.bar i.abu{background:#777}
.nilai{width:52px;text-align:right;color:#1DB954;font-weight:700}
.label{width:120px;color:#ddd;font-size:14px}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;padding:9px 12px;border-radius:8px}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#282828}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child{display:none}
</style>""", unsafe_allow_html=True)


def html(isi):
    st.markdown(isi, unsafe_allow_html=True)


def bar(persen, kelas=""):
    persen = max(0, min(100, persen))
    return f'<div class="bar" style="flex:1"><i class="{kelas}" style="width:{persen:.0f}%"></i></div>'


if not DATA.exists():
    st.error("File data\\lagu_indo.csv tidak ditemukan.")
    st.stop()
df, z = muat(str(DATA))
semua = np.arange(len(df))
genre_semua = df["set_genre"].explode().dropna()


def url_spotify(j, embed=False):
    jalur = "embed/track" if embed else "track"
    return f"https://open.spotify.com/{jalur}/{df.at[j, 'track_id']}"


def pemutar(j):
    if hasattr(st, "iframe"):
        st.iframe(url_spotify(j, True), height=152)
    else:
        components.iframe(url_spotify(j, True), height=152)


def daftar_lagu(idx, skor):
    for no, (j, s) in enumerate(zip(idx, skor), 1):
        g = ", ".join(sorted(df.at[j, "set_genre"])[:2]) or "tanpa genre"
        html(f'<div class="baris"><span class="sub">{no}</span>'
             f'<div class="nama">{escape(str(df.at[j, "artists"]))}'
             f'<div class="sub">{escape(g)}</div></div>'
             f'{bar(s * 100)}<span class="nilai">{s:.2f}</span>'
             f'<a href="{url_spotify(j)}" target="_blank" title="Buka di Spotify">\u25B6</a></div>')


genre_semua = genre_semua[genre_semua != "indonesian"]
daftar_genre = sorted(genre_semua.unique())
nama = sorted(df["artists"].astype(str))
awal = nama.index("To the Bone - Pamungkas") if "To the Bone - Pamungkas" in nama else 0


OTOMATIS = "Tidak perlu (cukup genre)"


def cari_form(kunci_form):
    """Pilih genre; judul lagu boleh dikosongkan."""
    jumlah = genre_semua.value_counts()
    a, b, c = st.columns([2, 3, 1])
    genre = a.selectbox("Pilih genre", list(jumlah.index) + ["Semua genre"],
                        format_func=lambda g: f"{g} ({jumlah[g]} lagu)" if g in jumlah else g,
                        key=f"{kunci_form}_genre")
    kandidat = semua
    if genre != "Semua genre":
        kandidat = semua[df["set_genre"].apply(lambda s: genre in s).to_numpy()]
    judul = sorted(df.loc[kandidat, "artists"].astype(str))
    lagu = b.selectbox("Mirip lagu tertentu (opsional)", [OTOMATIS] + judul,
                       key=f"{kunci_form}_lagu")
    n = c.selectbox("Jumlah", [5, 10, 20], index=1, key=f"{kunci_form}_n")
    if lagu == OTOMATIS:
        i, q = None, z[kandidat].mean(axis=0)
        acuan = "semua genre" if genre == "Semua genre" else f"genre {genre}"
    else:
        i = int(df.index[df["artists"].astype(str) == lagu][0])
        q, acuan = z[i], lagu
    return i, q, n, kandidat, acuan


def baris_bar(label, persen, teks):
    html(f'<div class="baris"><span class="label">{escape(label)}</span>{bar(persen)}'
         f'<span class="nilai">{teks}</span></div>')


st.sidebar.markdown("## \U0001F3B5 Music Recommender")
menu = st.sidebar.radio("Menu", ["Rekomendasi Lagu", "Dataset Big Data"],
                        label_visibility="collapsed")
st.sidebar.caption("Content-based filtering\n\nCosine similarity, 9 fitur audio")

if menu == "Rekomendasi Lagu":
    st.title("Rekomendasi Berdasarkan Lagu")
    st.caption("Temukan lagu Indonesia dengan karakter audio yang mirip dengan favoritmu.")
    artis = df["artists"].str.rsplit(" - ", n=1).str[-1].nunique()
    html('<div class="kartu">' + "".join(
        f"<div><span>{k}</span><b>{v}</b></div>" for k, v in (
            ("Total lagu", len(df)), ("Artis", artis),
            ("Genre unik", len(daftar_genre)))) + "</div>")
    i, q, n, kandidat, acuan = cari_form("rek")
    idx, skor = rekomendasi(z, i, n, kandidat, q)
    kiri, kanan = st.columns([1.5, 1])
    with kiri:
        st.subheader(f"Rekomendasi untuk {acuan}")
        if i is not None:
            cg = cocok_genre(df, i, idx)
            if not np.isnan(cg):
                html(f'<div class="sub">Kecocokan genre: {cg:.0f}% rekomendasi berbagi minimal 1 genre</div><br>')
        daftar_lagu(idx, skor)
    with kanan:
        st.subheader("Pemutar")
        putar = st.selectbox("Pilih lagu", list(idx) if i is None else [i, *idx], format_func=lambda j: df.at[j, "artists"])
        if putar is not None:
            pemutar(putar)
        st.subheader("Profil audio")
        html('<div class="sub">Hijau: pilihan Anda. Abu-abu: rata-rata semua lagu.</div>')
        for f in FITUR[:7]:
            html(f'<div class="baris"><span class="label">{f.title()}</span>'
                 f'<div style="flex:1;display:grid;gap:4px">{bar((df.loc[kandidat, f].mean() if i is None else df.at[i, f]) * 100)}'
                 f'{bar(df[f].mean() * 100, "abu")}</div></div>')

else:
    st.title("Dataset Big Data Musik")
    st.caption("Ringkasan data yang menjadi dasar sistem rekomendasi.")

    tahun = df["year"].dropna() if "year" in df else pd.Series(dtype=float)
    html('<div class="kartu">' + "".join(
        f"<div><span>{k}</span><b>{v}</b></div>" for k, v in (
            ("Jumlah lagu", f"{len(df):,}"), ("Fitur audio", len(FITUR)),
            ("Genre unik", len(daftar_genre)),
            ("Rentang tahun", f"{int(tahun.min())}-{int(tahun.max())}" if len(tahun) else "-"))) + "</div>")

    st.subheader("Genre terbanyak")
    top = genre_semua.value_counts().head(10)
    for g, jml in top.items():
        baris_bar(g, 100 * jml / top.iloc[0], f"{jml}")

    st.subheader("Rata-rata fitur audio")
    for f in FITUR[:7]:
        baris_bar(f.title(), df[f].mean() * 100, f"{df[f].mean():.2f}")

    st.subheader("Contoh data")
    st.dataframe(df[["artists", "year", "popularity"] + FITUR].head(50), width="stretch")
