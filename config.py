import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    SECRET_KEY = os.getenv('SECRET_KEY', 'fallback-secret-key')
    PERMANENT_SESSION_LIFETIME = 3600  # 1 hour session expiry

    # MySQL
    DB_HOST     = os.getenv('DB_HOST', 'localhost')
    DB_USER     = os.getenv('DB_USER', 'root')
    DB_PASSWORD = os.getenv('DB_PASSWORD', '')
    DB_NAME     = os.getenv('DB_NAME', 'claritymed_db')

    MAX_CONTENT_LENGTH  = 16 * 1024 * 1024  # 16 MB upload limit
    ALLOWED_EXTENSIONS  = {'png', 'jpg', 'jpeg', 'webp'}