from dotenv import load_dotenv
import os

load_dotenv()

print("API_TOKEN =", os.getenv("API_TOKEN"))
# print("BRIGHT_DATA_API_KEY =", os.getenv("BRIGHT_DATA_API_KEY"))
print("OPENAI_API_KEY =", os.getenv("OPENAI_API_KEY"))
print("WEB_UNLOCKER_ZONE =", os.getenv("WEB_UNLOCKER_ZONE"))
