import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Policy Chatbot", page_icon="💬")
st.title("💬 Company Policy Chatbot")
st.caption("Ask a question and I'll answer from the company policy document.")

# st.session_state remembers things between reruns of the script
if "messages" not in st.session_state:
    st.session_state.messages = []


def ask_api(question):
    """Send the question to the backend. Returns (answer, sources). Never crashes the page."""
    try:
        response = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=30)
    except requests.Timeout:
        return "The server took too long to answer. Please try again.", []
    except requests.ConnectionError:
        return f"Cannot reach the backend at {API_URL}. Is the API running?", []
    except requests.RequestException:
        return "Something went wrong while contacting the server.", []

    if response.status_code == 200:
        data = response.json()
        return data["answer"], data["sources"]
    if response.status_code == 422:
        return "Please type a question between 3 and 500 characters.", []
    if response.status_code == 503:
        return "The service is temporarily unavailable. Please try again in a moment.", []
    return f"Unexpected error from the server (status {response.status_code}).", []


def show_sources(sources):
    """Display the policy sections the answer was based on."""
    if sources:
        with st.expander("Sources"):
            for s in sources:
                page = f", page {int(s['page'])}" if s.get("page") is not None else ""
                st.markdown(f"**{s.get('heading') or s['source']}** ({s['source']}{page}) · score {s['score']:.2f}")
                st.text(s["text"])


# Redraw the whole conversation so far
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant":
            show_sources(message["sources"])

# The chat box at the bottom of the page
question = st.chat_input("Ask a question about company policy...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the policy..."):
            answer, sources = ask_api(question)
        st.write(answer)
        show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )