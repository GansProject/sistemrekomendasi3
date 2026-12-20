import ast, time, platform, sys
import numpy as np, pandas as pd

FITUR = ["acousticness","danceability","energy","instrumentalness","liveness",
         "speechiness","valence","loudness","tempo"]
raw = pd.read_csv("data/lagu_indo.csv")
df = raw.dropna(subset=FITUR + ["artists"])
n_setelah_na = len(df)
df = df.drop_duplicates("artists").drop_duplicates("track_id").reset_index(drop=True)

def bg(t):
    try:
        return set(ast.literal_eval(t))
    except Exception:
        return set()

df["g"] = df["genres"].apply(bg)
x = df[FITUR].to_numpy(float)
sd = x.std(axis=0)
z = (x - x.mean(axis=0)) / np.where(sd == 0, 1, sd)
semua = np.arange(len(df))
norm_z = np.linalg.norm(z, axis=1)
sets = df["g"].tolist()

def rek(i, n, alg):
    q = z[i]
    if alg == "cos":
        d = norm_z * np.linalg.norm(q)
        s = z @ q / np.where(d == 0, 1, d)
    else:
        s = 1 / (1 + np.linalg.norm(z - q, axis=1))
    idx = semua[semua != i]
    idx = idx[np.argsort(-s[idx], kind="stable")][:n]
    return idx, s[idx]

def cocok(i, idx):
    asal = sets[i] - {"indonesian"}
    if not asal or len(idx) == 0:
        return np.nan
    return 100 * np.mean([bool(asal & sets[j]) for j in idx])

bergenre = [i for i in semua if sets[i] - {"indonesian"}]
genre_all = pd.Series([g for s in sets for g in (s - {"indonesian"})])

print("=== 1. DATASET ===")
print("python:", sys.version.split()[0], "| pandas:", pd.__version__, "| numpy:", np.__version__, "|", platform.system(), platform.release())
print("baris mentah:", len(raw), "| setelah buang kosong:", n_setelah_na, "| setelah buang duplikat (dipakai):", len(df))
print("artis unik:", df["artists"].str.rsplit(" - ", n=1).str[-1].nunique())
print("genre unik (tanpa 'indonesian'):", genre_all.nunique())
print("lagu punya genre spesifik:", len(bergenre), "| tanpa genre spesifik:", len(df) - len(bergenre))
print("rata-rata genre per lagu (yang punya):", round(np.mean([len(sets[i] - {'indonesian'}) for i in bergenre]), 2))

print("\n=== 2. 10 GENRE TERBANYAK ===")
print(genre_all.value_counts().head(10).to_string())

print("\n=== 3. STATISTIK FITUR AUDIO (mean | std | min | max) ===")
for f in FITUR:
    print(f"{f:18s} {df[f].mean():9.3f} {df[f].std():9.3f} {df[f].min():9.3f} {df[f].max():9.3f}")

print("\n=== 4-5. EVALUASI (% rekomendasi segenre, semua lagu bergenre) ===")
hasil = {}
for alg in ("cos", "knn"):
    hasil[alg] = {i: rek(i, 20, alg)[0] for i in bergenre}
acak = np.mean([100 * sum(bool((sets[a] - {"indonesian"}) & sets[j]) for j in range(len(sets)) if j != a) / (len(sets) - 1) for a in bergenre])
print(f"Tebak acak: {acak:.2f}%   | lagu diuji: {len(bergenre)}")
for n in (5, 10, 20):
    c = np.nanmean([cocok(i, hasil["cos"][i][:n]) for i in bergenre])
    k = np.nanmean([cocok(i, hasil["knn"][i][:n]) for i in bergenre])
    irisan = np.mean([100 * len(set(hasil["cos"][i][:n]) & set(hasil["knn"][i][:n])) / n for i in bergenre])
    print(f"N={n:2d} | Cosine {c:6.2f}% | KNN {k:6.2f}% | selisih {abs(c-k):5.2f} poin | Cosine di atas acak {c-acak:6.2f} poin | irisan top-N Cosine&KNN {irisan:5.1f}%")

print("\n=== 6. PER GENRE (N=10, genre dengan >= 20 lagu, 5 terbesar) ===")
for g, jml in genre_all.value_counts().head(5).items():
    ids = [i for i in bergenre if g in sets[i]]
    c = np.nanmean([cocok(i, hasil["cos"][i][:10]) for i in ids])
    k = np.nanmean([cocok(i, hasil["knn"][i][:10]) for i in ids])
    print(f"{g:25s} lagu={jml:4d} | Cosine {c:6.2f}% | KNN {k:6.2f}%")

print("\n=== 7. WAKTU PER PERMINTAAN (N=10, 200 lagu acak, seed 42) ===")
rng = np.random.default_rng(42)
uji = rng.choice(semua, size=min(200, len(semua)), replace=False)
for alg, nama in (("cos", "Cosine"), ("knn", "KNN")):
    t = []
    for i in uji:
        t0 = time.perf_counter(); rek(i, 10, alg); t.append((time.perf_counter() - t0) * 1000)
    print(f"{nama}: median {np.median(t):.2f} ms | persentil-95 {np.percentile(t, 95):.2f} ms")

print("\n=== 8. CONTOH KELUARAN ===")
a = bergenre[0]
print("Lagu acuan:", df.at[a, "artists"], "| genre:", sorted(sets[a])[:4])
for alg, nama in (("cos", "Cosine"), ("knn", "KNN")):
    idx, s = rek(a, 5, alg)
    print(nama)
    for j, sk in zip(idx, s):
        print(f"  {df.at[j, 'artists']} | {', '.join(sorted(sets[j] - {'indonesian'})[:3])} | skor {sk:.3f}")
