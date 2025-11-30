from dotenv import load_dotenv
from gradio.components.textbox import Textbox
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
import gradio as gr


load_dotenv()

llm_model=ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)


# ConversationBufferMemory This is a memory class in LangChain that stores the entire conversation history in a buffer (like a running log).
# It’s useful when you want your chatbot or agent to remember everything said so far.

# memory_key="chat_history" This sets the name of the variable under which the conversation history will be stored.
# For example, when you pass inputs/outputs around in LangChain, the memory will inject the conversation into a field called "chat_history".
# Think of it as the dictionary key where the memory lives.

# return_messages=True By default, memory might return the conversation as a single string.
# Setting this to True makes it return the history as a list of structured Message objects (like HumanMessage, AIMessage).
memory=ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

conversation_prompt=ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant.use the conversation history to provide context-aware responses."),
    ("placeholder", "{chat_history}"),
    ("human", "{input}")
])

chain=(
    RunnablePassthrough.assign(
        chat_history=lambda x: memory.load_memory_variables(x)["chat_history"]
    )
    | conversation_prompt
    | llm_model
)

def conversation(input_text):
    response=chain.invoke({ "input": input_text})
    memory.save_context({"input": input_text},
                        {"output": response.content}
                        )
    return response.content

# gradio interface for chatbot
user_interface=gr.Interface(
    fn=conversation,
    inputs=gr.Textbox(label="Input", lines=5, placeholder="Enter your query here..."),
    outputs=Textbox(label="Output", lines=10, placeholder="Bot's response will appear here...")
)

user_interface.launch(server_name="127.0.0.1", server_port=8080, share=False)
