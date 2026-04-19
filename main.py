from core.stt import SpeechToText
from core.tts import TextToSpeech
from core.llm import LargeLanguageModel
from core.friday import Friday
import asyncio

async def main():
    STT = SpeechToText()
    TTS = TextToSpeech()
    LLM = LargeLanguageModel()
    friday = Friday(STT, LLM, TTS)
    while True:
        await friday.run()

if __name__ == "__main__":
    asyncio.run(main())
