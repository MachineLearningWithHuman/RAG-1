from app.core.secrets import load_secret_files

# Before any module reads JWT_SECRET_KEY, DATABASE_URL, ...
load_secret_files()
