from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# Now you can access the key
api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
openai = os.getenv("OPENAI_API_KEY")

print("API key loaded:", api_key[:5] + "..." if api_key else "Not found")
print("OpenAI key loaded:", openai[:5] + "..." if openai else "Not found")