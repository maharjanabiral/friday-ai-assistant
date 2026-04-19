class Friday:
    def __init__(self, STT, LLM, TTS):
        self.STT = STT
        self.LLM = LLM
        self.TTS = TTS
    
    async def run(self):
        user_query, latency = self.STT.transcribe()
        print(f"{user_query} {latency}ms")
        llm_response = self.LLM.ask(user_query)
        await self.TTS.speak(llm_response)

