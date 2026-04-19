import asyncio
import edge_tts
import sounddevice as sd
import soundfile as sf
import io
import numpy as np

class TextToSpeech:
    async def speak(self, text):
        communicate = edge_tts.Communicate(text=text, voice="en-US-MichelleNeural")
        audio_buffer = b""
        async for chunk in communicate.stream():
            if chunk['type'] == 'audio':
                audio_buffer += chunk['data']
        audio_data, samplerate = sf.read(io.BytesIO(audio_buffer))
        sd.play(audio_data, samplerate=samplerate)
        sd.wait()
    