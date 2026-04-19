from ov_whisper.realtime import RealTimeTranscriber

MODEL_DIR = "models/whisper-small-ov"
DEVICE    = "GPU"

class SpeechToText:
    def __init__(self):
        self.transcriber = RealTimeTranscriber(MODEL_DIR, DEVICE)

    def transcribe(self):
        print("Listening.....")
        for text, latency in self.transcriber.run():
            return text, latency
            
if __name__ == "__main__":
    stt = SpeechToText()
    stt.transcribe()