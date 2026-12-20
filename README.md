# 🎵 Sistem Rekomendasi Musik Indonesia (Tugas Big Data)

Sistem rekomendasi lagu Indonesia berbasis **content-based filtering** dari dataset Spotify.
Proyek ini dibuat khusus untuk mata kuliah **Big Data**.

## Alur Big Data

1. **Pengumpulan data**: dataset Spotify (`data_w_genres.csv`, ratusan ribu lagu).
2. **Pemrosesan skala besar**: `filter_indonesia.py` membaca CSV per-chunk (200.000 baris) agar hemat memori, lalu menyaring lagu Indonesia menjadi `lagu_indo.csv`.
3. **Preprocessing**: pembersihan data, hapus duplikat, standarisasi (z-score) 9 fitur audio.
4. **Model**: cosine similarity antar vektor fitur audio.
5. **Penyajian**: dashboard Streamlit (dan API FastAPI opsional).

## Fitur Audio (9)

acousticness, danceability, energy, instrumentalness, liveness, speechiness, valence, loudness, tempo.

## Cara Menjalankan

```bash
pip install -r requirements.txt
streamlit run dashboard_simple.py
```

Pastikan `lagu_indo.csv` berada di folder proyek (atau di `data/`).

## Menu Dashboard

- **Rekomendasi Lagu**: pilih genre dan/atau lagu acuan, dapatkan 5/10/20 lagu paling mirip, lengkap dengan pemutar Spotify dan profil audio.
- **Dataset Big Data**: ringkasan dataset (jumlah lagu, genre terbanyak, rata-rata fitur audio, contoh data).

## API (opsional)

```bash
python backend_api.py     # http://localhost:8000
```

Endpoint: `/api/dataset-info`, `/api/songs?q=`, `/api/recommend/{idx}`.
