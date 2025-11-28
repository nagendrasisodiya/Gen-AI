from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()
gemini = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
prompt = "Explain quantum computing in simple terms"
gemini_response = gemini.invoke(prompt)
print(gemini_response)