# AI Chat Application

A chat app built with Python, Streamlit and the Groq LLM API.

**Live demo:** <paste your Streamlit URL here>

## Features
- Secure API authentication via environment variable / Streamlit secrets
- System, user and assistant messages with full chat history
- Custom instructions (system prompt) editable in the UI
- Tunable temperature, max tokens and history length (token control)
- Structured (JSON) response mode, rendered cleanly
- Error handling (invalid key, rate limit, network) with retry/backoff
- Token usage and estimated cost tracker
- Clear chat and download chat history

## Run locally
```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key      # Windows PowerShell: $env:GROQ_API_KEY="your_key"
streamlit run app.py
```
Get a free key at https://console.groq.com/keys

## Deploy
Push to GitHub, then deploy on https://share.streamlit.io and add
`GROQ_API_KEY = "your_key"` under Advanced settings > Secrets.
