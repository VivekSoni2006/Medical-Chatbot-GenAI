import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("Google API key is missing")

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL"),
    max_retries=2
)

response = llm.invoke("Reply with: Gemini connection successful")

print(response.text)