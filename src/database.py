import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# Membaca konfigurasi .env
load_dotenv()

# Mengambil konfigurasi database
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")

# Membuat database URL
DATABASE_URL = (
    f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# Membuat engine
engine = create_engine(DATABASE_URL)

# Menguji koneksi
with engine.connect() as connection:
    result = connection.execute(text("SELECT version()"))
    print("Koneksi PostgreSQL berhasil!")
    print(result.fetchone()[0])