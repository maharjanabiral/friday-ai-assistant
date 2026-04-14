from stt import transcribe
from llm import ask
from friday import speak
import asyncio

def main():
    while True:
        user_query = transcribe()
        llm_response = ask(user_query)
        asyncio.run(speak(llm_response))

if __name__ == "__main__":
    main()
