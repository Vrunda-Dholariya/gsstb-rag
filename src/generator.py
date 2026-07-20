"""
generator.py - Turn a question + retrieved chunks into a grounded , cited answer
"""

import os
from dotenv import load_dotenv
from groq import Groq
from src.retriever import hybrid_search

load_dotenv()


def _get_api_key():
    """
    Read the Groq key from the environment (.env locally) and fall back to
    Streamlit secrets, which is how the key is provided when deployed.
    """
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key

    try:
        import streamlit as st
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to a .env file locally, "
            "or to Streamlit secrets when deploying."
        )


client=Groq(api_key=_get_api_key())
LLM_MODEL="llama-3.3-70b-versatile"
SYSTEM_PROMPT="""You are a helpful study assistant for school students.
You answer questions using ONLY the textbook excerpts provided in the CONTEXT.

Follow these rules strictly:
1. Use ONLY the information in the CONTEXT. Never use outside knowledge.
2. If the CONTEXT does not contain the answer, reply EXACTLY:
    "I could not find this information in the provided textbooks.
3. Never guess or invent facts.
4. Write a clear, student-friendly answer.
5. At the end, add a "Sources:" line listing ONLY the textbook name(s) and page
   number(s) you actually used to write your answer. Do NOT list sources you did
   not use. Format: "Sources: Std9_Science.pdf (page 98)"
 
"""
CONDENSE_PROMPT="""You write follow-up questions so they can stand alone.

Given the CONVERSATION HISTORY and a FOLLOW_UP QUESTION, rewrite the follow-up as a complete,
standalone question that makes sense without the history.

Rules:
- Replace pronouns like "it", "that", "this", "they" with what they refer to.
- Keep the user's intent and any style requests (e.g. "more simply", "in short").
- If the question is already standalone, return it UNCHANGED.
- Return ONLY the rewritten question. No explanation, no quotes.
"""

def condense_question(question, chat_history, max_turns=3):
    """Rewrite a follow-up question into a stanalone question"""
    if not chat_history:
        return question
    
    recent=chat_history[-max_turns * 2:]

    history_text="\n".join(
        f"{msg['role'].upper()}: {msg['content']}" for msg in recent
    )

    user_message=(
        f"CONVERSATION HISTORY:\n{history_text}\n\n"
        f"FOLLOW-UP QUESTION: {question}\n\n"
        f"STANDALONE QUESTION:"
    )

    response=client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": CONDENSE_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()
def format_context(chunks):
    """Turn retrieved chunks into a labelled text block for the LLM."""
    parts=[]
    for i, chunk in enumerate(chunks, start=1):
        label=f"[Source {i}: {chunk['source']}, page {chunk['page']}]"
        parts.append(f"{label}\n{chunk['text']}")
    return "\n\n".join(parts)
def stream_answer(question, chat_history=None, top_k=5):
    """Same as answer_question, but streams the answer piece by piece."""
    search_query = condense_question(question, chat_history)
    chunks = hybrid_search(search_query, top_k=top_k)
    context = format_context(chunks)

    user_message = f"CONTEXT:\n{context}\n\nQUESTION: {search_query}"

    stream = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.1,
        stream=True,
    )

    def token_generator():
        for part in stream:
            token = part.choices[0].delta.content
            if token:
                yield token

    return token_generator(), chunks, search_query

def answer_question(question, chat_history=None, top_k=5):
    """Condense the question, retrieve context, and generate a grounded answer."""
    search_query=condense_question(question, chat_history)

    chunks=hybrid_search(search_query, top_k=top_k)
    context=format_context(chunks)

    user_message=f"CONTEXT:\n{context}\n\nQUESTION: {search_query}"

    response=client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.1,
    )
    answer=response.choices[0].message.content
    return answer, chunks, search_query

if __name__ == "__main__":
    test_questions=[
        "What is photosynthesis?",
        "Who won FIFA World Cup in 2022?"
    ]
    for question in test_questions:
        print("="*60)
        print(f"Question: {question}")
        print("="*60)
        answer, chunks, search_query=answer_question(question)
        print(answer)
        print()