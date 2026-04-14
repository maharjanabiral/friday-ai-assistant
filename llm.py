import os
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7
)

prompt = PromptTemplate(
    input_variables=["query"],
    template="""You are a voice assistant. Answer the following query in a conversational, natural speaking style.
    
Rules:
- Keep answers short and concise (2-3 sentences max)
- Never use bullet points or numbered lists
- Never use markdown formatting
- Speak like a human, not a document
- No asterisks, dashes, or special characters

Query: {query}"""
)

chain = prompt | llm

def ask(query: str) -> str:
    result = chain.invoke({"query": {query}})
    return result.content

if __name__ == "__main__":
    print(ask("What is machine learning?"))