import os
from dotenv import load_dotenv

load_dotenv()

# Gemini API Key
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Authentication settings
AUTH_FILE = "users.json"