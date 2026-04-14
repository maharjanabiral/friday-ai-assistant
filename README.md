# FRIDAY Voice Assistant (TTS + STT + LLM)

A real-time voice assistant that combines speech-to-text, large language models, and text-to-speech to create a conversational AI system with a FRIDAY-like experience.

---

# Features

- Real-time microphone input
- Speech-to-text using Whisper
- AI responses using Gemini or LangChain-compatible LLMs
- Text-to-speech output
- Near real-time interaction loop using audio chunking
- Modular design for easy extension

---

# Architecture

Mic Input → Audio Buffer → Speech-to-Text (Whisper) → Text  
→ LLM (Gemini / LangChain) → Response Text  
→ Text-to-Speech (TTS) → Audio Playback