"""
Modul preprocessing teks untuk aplikasi analisis sentimen Gojek.

Preprocessing dibuat MINIMAL (lowercase, hapus URL/angka/tanda baca berlebih,
rapikan spasi) karena TfidfVectorizer di dalam pipeline model sudah menangani
tokenisasi & n-gram sendiri. Jika model kamu dilatih dengan preprocessing lain
(mis. stemming Sastrawi, hapus stopword), sesuaikan fungsi clean_text() di
bawah ini supaya konsisten dengan proses training.
"""

import re
import string


def clean_text(text: str) -> str:
    """Membersihkan satu teks review sebelum masuk ke model.

    Langkah:
    1. Lowercase
    2. Hapus URL
    3. Hapus mention/hashtag (@user, #tag) — umum di review app store
    4. Hapus angka
    5. Hapus tanda baca
    6. Rapikan spasi berlebih
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()

    return text


def clean_batch(texts):
    """Membersihkan list/Series teks sekaligus."""
    return [clean_text(t) for t in texts]
