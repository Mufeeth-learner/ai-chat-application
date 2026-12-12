"""AI Chat Application - Streamlit + Groq LLM API.

Covers: API auth via environment variables, system/user/assistant messages,
chat history, custom instructions, parameter + token control, structured
(JSON) responses, error handling, and basic cost tracking.
"""
import json
import os
import time

import streamlit as st
from groq import (APIConnectionError, APIStatusError, AuthenticationError,
                  Groq, RateLimitError)

st.set_page_config(page_title="AI Chat Application", page_icon="💬")

# Approximate USD price per 1M tokens (input, output) - for a basic cost estimate
MODELS = {
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}

JSON_INSTRUCTION = (
    "Reply ONLY with a JSON object with keys: "
    '"answer" (string), "key_points" (list of short strings), '
    '"confidence" (one of "low", "medium", "high").'
)


def get_api_key():
    """Read the key from env var first, then Streamlit secrets. Never hard-code it."""
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


def call_llm(client, messages, model, temperature, max_tokens, json_mode, retries=3):
    """Call the API with simple retry/backoff for rate limits and network errors."""
    kwargs = dict(model=model, messages=messages,
                  temperature=temperature, max_tokens=max_tokens)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    for attempt in range(retries):
        try:
            return client.chat.completions.create(**kwargs)
        except (RateLimitError, APIConnectionError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def render(content, as_json):
    """Show a reply; pretty-print structured JSON when possible."""
    if as_json:
        try:
            data = json.loads(content)
            st.markdown(data.get("answer", ""))
            for point in data.get("key_points", []):
                st.markdown(f"- {point}")
            st.caption(f"Confidence: {data.get('confidence', 'n/a')}")
            return
        except json.JSONDecodeError:
            pass
    st.markdown(content)


# ---------- session state ----------
st.session_state.setdefault("messages", [])  # [{"role", "content", "json"}]
st.session_state.setdefault("tokens_in", 0)
st.session_state.setdefault("tokens_out", 0)

# ---------- sidebar: settings ----------
with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Model", list(MODELS))
    custom = st.text_area("Custom instructions (system prompt)",
                          "You are a helpful, concise assistant.")
    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)
    max_tokens = st.slider("Max response tokens", 50, 1500, 500, 50)
    history_limit = st.slider("Messages of history to send", 2, 20, 10, 2)
    json_mode = st.toggle("Structured (JSON) response")

    price_in, price_out = MODELS[model]
    cost = (st.session_state.tokens_in * price_in
            + st.session_state.tokens_out * price_out) / 1_000_000
    st.subheader("Usage")
    st.write(f"Input tokens: {st.session_state.tokens_in}")
    st.write(f"Output tokens: {st.session_state.tokens_out}")
    st.write(f"Estimated cost: ${cost:.6f}")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.tokens_in = st.session_state.tokens_out = 0
        st.rerun()
    if st.session_state.messages:
        st.download_button("Download chat (JSON)",
                           json.dumps(st.session_state.messages, indent=2),
                           "chat_history.json")

# ---------- main ----------
st.title("💬 AI Chat Application")
st.caption("Built with Python, Streamlit and the Groq LLM API")

api_key = get_api_key()
if not api_key:
    st.error("GROQ_API_KEY is not set. Add it as an environment variable "
             "or in Streamlit secrets (see README).")
    st.stop()
client = Groq(api_key=api_key)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        render(msg["content"], msg["json"] and msg["role"] == "assistant")

prompt = st.chat_input("Type your message...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt, "json": json_mode})
    with st.chat_message("user"):
        st.markdown(prompt)

    system = custom + (" " + JSON_INSTRUCTION if json_mode else "")
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages[-history_limit:]]
    payload = [{"role": "system", "content": system}] + history

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                resp = call_llm(client, payload, model, temperature, max_tokens, json_mode)
            reply = resp.choices[0].message.content
            st.session_state.tokens_in += resp.usage.prompt_tokens
            st.session_state.tokens_out += resp.usage.completion_tokens
            render(reply, json_mode)
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "json": json_mode})
            st.rerun()
        except AuthenticationError:
            st.error("Invalid API key. Check GROQ_API_KEY.")
        except RateLimitError:
            st.error("Rate limit reached. Wait a moment and try again.")
        except APIConnectionError:
            st.error("Network problem. Check your connection and retry.")
        except APIStatusError as e:
            st.error(f"API error ({e.status_code}). Try again or change settings.")
