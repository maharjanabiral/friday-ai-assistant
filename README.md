# FRIDAY Voice Assistant
 
> A real-time conversational AI system powered by a custom **ov-whisper** inference engine, Intel Arc GPU acceleration, LangChain orchestration, and neural text-to-speech — running end-to-end on consumer hardware.
 
---
 
## Architecture
 
```
┌─────────────────────────────────────────────────────────────────┐
│  INPUT LAYER                                                    │
│                                                                 │
│  Microphone ──► Audio Buffer (chunked) ──► VAD                 │
│                                            (speech detection)  │
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│  SPEECH-TO-TEXT LAYER                                           │
│                                                                 │
│  Intel Arc GPU ──► ov-whisper engine                           │
│                    (OpenVINO runtime · Whisper model)           │
│                    faster-whisper / CTranslate2 ✗ unsupported  │
└────────────────────────────┬────────────────────────────────────┘
                             │ transcript
┌────────────────────────────▼────────────────────────────────────┐
│  LLM LAYER                                                      │
│                                                                 │
│  LangChain ──► Gemini / LLM backend ◄── FRIDAY prompt template │
│  (context + memory)   (response generation)                    │
└────────────────────────────┬────────────────────────────────────┘
                             │ response text
┌────────────────────────────▼────────────────────────────────────┐
│  OUTPUT LAYER                                                   │
│                                                                 │
│  TTS engine ──► Audio playback ──────────────────────┐         │
│                 (speaker output)                      │         │
└───────────────────────────────────────────────────────┘         │
         ▲                                                        │
         └──────────────── continuous loop ◄──────────────────────┘
```
 
---
 
## Features
 
- **Real-time microphone input** with voice activity detection (VAD) — no push-to-talk required
- **Custom ov-whisper engine** — a bespoke OpenVINO-based Whisper inference engine built to run on Intel Arc GPUs, filling the gap left by `faster-whisper` and `CTranslate2` which do not support Intel Arc
- **Intel Arc GPU acceleration** — full GPU utilisation via the OpenVINO runtime; Whisper model weights converted to OpenVINO IR format for native dispatch
- **LangChain orchestration** — conversation context, memory persistence, and tool-use support
- **Pluggable LLM backends** — works with Gemini or any LangChain-compatible model
- **Neural text-to-speech** — natural voice response playback
- **Near real-time interaction loop** — audio chunking keeps latency minimal end-to-end
- **Modular design** — each layer (STT, LLM, TTS) is independently replaceable
---
 
## Why ov-whisper?
 
Standard Whisper inference libraries (`faster-whisper`, `CTranslate2`) rely on CUDA/cuDNN and do not dispatch to Intel Arc GPUs. FRIDAY ships a custom engine — `ov-whisper` — that:
 
1. Converts Whisper model weights to the **OpenVINO IR format** offline
2. Uses the **OpenVINO runtime** to schedule inference directly on the Intel Arc GPU
3. Exposes the same transcription interface as the standard Whisper API so the rest of the pipeline is unaffected
This makes FRIDAY the only voice assistant in this stack capable of running accelerated Whisper on Intel Arc hardware without a CPU-only fallback.
 
---
 
## Stack
 
| Layer | Component | Notes |
|---|---|---|
| Microphone input | `pyaudio` / `sounddevice` | Streaming capture |
| Voice activity detection | VAD | Silence trimming |
| Speech-to-text | `ov-whisper` (custom) | OpenVINO + Intel Arc GPU |
| LLM orchestration | LangChain | Memory, tools, routing |
| LLM backend | Gemini (or any LangChain LLM) | Pluggable |
| Text-to-speech | TTS engine | Neural voice output |
| Audio playback | System audio | Speaker output |
 
---
 
## Getting Started
 
### Prerequisites
 
- Python 3.10+
- Intel Arc GPU with the latest drivers
- [Intel OpenVINO Toolkit](https://www.intel.com/content/www/us/en/developer/tools/openvino-toolkit/overview.html)
- A Gemini API key (or another LangChain-compatible LLM configured)
### Installation
 
```bash
git clone https://github.com/maharjanabeeral/friday-voice-assistant
cd friday-voice-assistant
uv sync
```
 
### Model setup (ov-whisper)
 
Convert the Whisper model to OpenVINO IR format before first run:
 
```bash
python scripts/export_model.py
```

### Run
 
```bash
python main.py
```
 
Say something — FRIDAY listens, transcribes on the Intel Arc GPU, reasons with the LLM, and speaks the response back in near real-time.
 
---