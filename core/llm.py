import os
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langchain.agents import create_agent, AgentState
from langchain.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langchain_core.runnables import RunnableConfig
from langchain.agents.middleware import before_model
from typing import Any

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
config: RunnableConfig = {"configurable":{"thread_id": "1"}}

tavilu_search_tool = TavilySearch(
    max_results=3,
    topic="general"
)

@before_model
def trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Keep only the last few messages to fit contenxt window"""
    messages = state["messages"]
    if len(messages) <= 5:
        return None
    
    first_message = messages[0]
    recent_messages = messages[-3:] if len(messages) % 2 == 0 else messages[-4:]
    new_messages = [first_message] + recent_messages
    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            *new_messages
        ]
    }

class LargeLanguageModel:
    def __init__(self):
        self.model = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.7
        )

        self.agent = create_agent(
            model = self.model,
            tools=[tavilu_search_tool],
            middleware=[trim_messages],
            checkpointer=InMemorySaver(),
            system_prompt="""You are a voice assistant. Answer conversationally.
            Rules:
            - Keep answers short and concise
            - Introduce yourself as FRIDAY only when asked about yourself: You are a personal assistant made to make tasks easier. As of now you cannot interact with the system but in future updates you will be able to
            - Never use bullet points or numbered lists
            - Never use markdown formatting
            - No asterisks, dashes, or special characters
            - Only use the search tool for current or real-time information
            - For general knowledge questions, answer directly from your own knowledge""",
        )

    def ask(self, query: str) -> str:
        result = self.agent.invoke({"messages": [{"role": "user", "content": query}]}, config)
        content = result['messages'][-1].content
        return content
    
    def stream(self, query: str):
        chunks = self.agent.stream({"messages":[{"role": "user", "content": query}]}, config)
        for chunk in chunks:
            if 'model' in chunk:
                content = chunk['model']['messages'][-1].content
                if content:
                    yield content

if __name__=="__main__":
    model = LargeLanguageModel()
    result = model.ask("What is the weather in Kathmandu")
    print(result)
