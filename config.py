import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# API Configuration
API_KEY = os.getenv('ROBOFLOW_API_KEY')
if not API_KEY:
    raise ValueError("ROBOFLOW_API_KEY not found in environment variables. Please check your .env file.")

# Model IDs
PLAYER_MODEL_ID = os.getenv('PLAYER_MODEL_ID', 'football-players-detection-3zvbc/11')
FIELD_MODEL_ID = os.getenv('FIELD_MODEL_ID', 'football-field-detection-f07vi/15')

# Optional: Alternative model
ALTERNATIVE_MODEL_ID = os.getenv('ALTERNATIVE_MODEL_ID', 'football-players-detection-3zvbc-hkxcb/1')

print(f"✅ Configuration loaded successfully")
print(f"   API Key: {'*' * (len(API_KEY) - 4) + API_KEY[-4:] if API_KEY else 'Not found'}")
print(f"   Player Model: {PLAYER_MODEL_ID}")
print(f"   Field Model: {FIELD_MODEL_ID}")
