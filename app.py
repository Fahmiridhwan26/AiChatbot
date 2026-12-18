import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8000")
# This key proves to the backend that the request comes from our Streamlit app.
# It stays on the server running Streamlit and is never sent to the visitor's browser.
HEADERS = {"X-API-Key": os.getenv("API_KEY", "")}

st.set_page_config(page_title="Policy Chatbot", page_icon="💬")
st.title("💬 Company Policy Chatbot")
st.caption("Ask a question and I'll answer from the company policy document.")

# st.session_state remembers things between reruns of the script
if "messages" not in st.session_state:
    st.session_state.messages = []


def ask_api(question):
    """Send the question to the backend. Returns (answer, sources, request_id). Never crashes the page."""
    try:
        response = requests.post(f"{API_URL}/ask", json={"question": question}, headers=HEADERS, timeout=30)
    except requests.Timeout:
        return "The server took too long to answer. Please try again.", [], None
    except requests.ConnectionError:
        return f"Cannot reach the backend at {API_URL}. Is the API running?", [], None
    except requests.RequestException:
        return "Something went wrong while contacting the server.", [], None

    if response.status_code == 200:
        data = response.json()
        return data["answer"], data["sources"], data.get("request_id")
    if response.status_code == 422:
        return "Please type a question between 3 and 500 characters.", [], None
    if response.status_code in (401, 403):
        return "This app is not authorised to use the backend. Check the API_KEY setting.", [], None
    if response.status_code == 429:
        wait = response.headers.get("Retry-After", "a few")
        return f"You are asking too quickly. Please wait {wait} seconds and try again.", [], None
    if response.status_code == 503:
        return "The service is temporarily unavailable. Please try again in a moment.", [], None
    return f"Unexpected error from the server (status {response.status_code}).", [], None


def send_feedback(request_id, rating):
    """Tell the backend if an answer was good ('up') or bad ('down'). Returns True if it was saved."""
    try:
        response = requests.post(
            f"{API_URL}/feedback", json={"request_id": request_id, "rating": rating},
            headers=HEADERS, timeout=10,
        )
        return response.status_code == 200
    except requests.RequestException:
        return False


def show_sources(sources):
    """Display the policy sections the answer was based on."""
    if sources:
        with st.expander("Sources"):
            for s in sources:
                page = f", page {int(s['page'])}" if s.get("page") is not None else ""
                st.markdown(f"**{s.get('heading') or s['source']}** ({s['source']}{page}) · score {s['score']:.2f}")
                st.text(s["text"])


def show_feedback_buttons(message, position):
    """Thumbs up / down under an answer. Only answers the server recorded can be rated."""
    if not message.get("request_id"):
        return
    if message.get("feedback"):
        st.caption("Thanks for your feedback!")
        return
    up_col, down_col, _ = st.columns([1, 1, 8])
    for column, rating, label in ((up_col, "up", "👍"), (down_col, "down", "👎")):
        if column.button(label, key=f"{rating}-{position}"):
            if send_feedback(message["request_id"], rating):
                message["feedback"] = rating
                st.rerun()          # redraw, so the buttons are replaced by the thank-you line
            else:
                st.caption("Sorry, your feedback could not be saved.")


# Redraw the whole conversation so far
for position, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant":
            show_sources(message["sources"])
            show_feedback_buttons(message, position)

# The chat box at the bottom of the page
question = st.chat_input("Ask a question about company policy...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the policy..."):
            answer, sources, request_id = ask_api(question)
        st.write(answer)
        show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources, "request_id": request_id}
    )
    st.rerun()      # redraw so the new answer also gets its feedback buttons