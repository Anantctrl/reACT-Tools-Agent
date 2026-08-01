import requests
from os import environ
from dotenv import load_dotenv
load_dotenv()


API_KEY = environ.get('API_KE')

url = "https://api.groq.com/openai/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

payload = {
    "model": "llama-3.3-70b-versatile",
    # "messages": messages,
    # "temperature":temperature
}

response = requests.post(
    url,
    headers=headers,
    json=payload
)

result = response.json()

print(result["choices"][0]["message"]["content"])