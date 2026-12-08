"""Run: python check_model.py   -> lists models your key can use and tests one."""
import tomllib
from google import genai

cfg = tomllib.load(open(".streamlit/secrets.toml", "rb"))
client = genai.Client(api_key=cfg["GEMINI_API_KEY"])
print("Model in secrets.toml:", cfg.get("MODEL_NAME"))
print("\nModels your key can use for text generation:")
names = []
for m in client.models.list():
    if "generateContent" in (m.supported_actions or []):
        n = m.name.replace("models/", "")
        names.append(n)
        print("  ", n)
test = cfg.get("MODEL_NAME")
print(f"\nTesting '{test}' ...")
try:
    print("OK:", client.models.generate_content(model=test, contents="Say hi").text)
except Exception as e:
    print("FAILED:", e)
