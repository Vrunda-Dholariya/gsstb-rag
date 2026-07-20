"""
app.py — Streamlit chat interface for the GSSTB textbook RAG assistant.
"""

import streamlit as st
from src.generator import stream_answer

st.set_page_config(page_title="Textbook Q&A Assistant", page_icon="📚")

st.title("📚 Textbook Q&A Assistant")
st.caption("Ask questions from GSSTB Std 9–12 textbooks. "
           "Answers come only from the books, with page citations.")

# 1. Create the memory box (only the first time)
if "messages" not in st.session_state:
    st.session_state.messages = []

# 2. Re-draw the whole conversation so far
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("chunks"):
            with st.expander("📄 View sources"):
                for chunk in message["chunks"]:
                    st.markdown(f"**{chunk['source']} — page {chunk['page']}**")
                    st.caption(chunk["text"][:300] + "...")

# 3. The input box at the bottom
if question := st.chat_input("Ask a question from the textbooks..."):
    history = st.session_state.messages.copy()      # history BEFORE this question

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # b) Generate + show the assistant's answer
    with st.chat_message("assistant"):
        with st.spinner("Searching the textbooks..."):
            token_stream, chunks, search_query = stream_answer(question, history)

        if search_query.strip().lower() != question.strip().lower():
            st.caption(f"🔎 Searched for: *{search_query}*")

        answer = st.write_stream(token_stream)

        with st.expander("📄 View sources"):
            seen = set()
            for chunk in chunks:
                if (chunk['source'], chunk['page']) in seen:
                    continue
                else:
                    seen.add((chunk['source'], chunk['page']))
                    st.markdown(f"**{chunk['source']} — page {chunk['page']}**")
                    st.caption(chunk["text"][:300] + "...")


    # c) Save the assistant's message (with its sources) into memory
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "chunks": chunks,
    })
