import joblib
artifacts = joblib.load('model_artifacts.pkl')
print(list(artifacts.keys()))

from dotenv import load_dotenv
from supabase import create_client
import os

load_dotenv()

# Read environment variables
url = os.getenv("SUPABASE_URL")
key = os.getenv("SUPABASE_KEY")

print("URL:", url)
print("Key Loaded:", "Yes" if key else "No")

# Connect to Supabase
supabase = create_client(url, key)

# Test by reading the users table
response = supabase.table("users").select("*").execute()

print("Connection Successful!")
print(response.data)