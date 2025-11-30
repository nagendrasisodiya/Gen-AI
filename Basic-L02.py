import time

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
st=time.time()
llm=ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7)

# print(f"Time taken to load llm: {time.time()-st}")
# st=time.time()

# simple prompt with a system and human msg to set a tone for llm
prompt=ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that explains each point and concept clearly and with an simple example"),
    ("human", "explain {topic} in simple terms")
])
# print(f"Time taken to load prompt: {time.time()-st}")
# st=time.time()

# example of chaining in langchain
# where the output of one becomes input for the next in a chain
chain=prompt | llm
# print(f"Time taken to load chain: {time.time()-st}")
# st=time.time()

# invoking the chain
result=chain.invoke({ "topic": "Quantum Computing"})
# print(f"Time taken to invoke chain: {time.time()-st}")
# st=time.time()

print(result.content)

