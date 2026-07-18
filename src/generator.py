"""
generator.py - Turn a question + retrieved chunks into a grounded , cited answer
"""

import os
from dotenv import load_dotenv
from groq import Groq
from src.retriever import search

load_dotenv()
client=Groq(api_key=os.environ["GROQ_API_KEY"])
LLM_MODEL="llama-3.3-70b-versatile"
SYSTEM_PROMPT="""You are a helpful study assistant for school students.
You answer questions using ONLY the textbook excerpts provided in the CONTEXT.

Follow these rules strictly:
1. Use ONLY the information in the CONTEXT. Never use outside knowledge.
2. If the CONTEXT does not contain the answer, reply EXACTLY:
    "I could not find this information in the provided textbooks.
3. Never guess or invent facts.
4. Write a clear, student-friendly answer.
5. At the end, add a "Sources:" line listing the textbook name and page
number(s) you used, e.g. "Sources: Std9_Science.pdf (page 98)." 
"""

def format_context(chunks):
    """Turn retrieved chunks into a labelled text block for the LLM."""
    parts=[]
    for i, chunk in enumerate(chunks, start=1):
        label=f"[Source {i}: {chunk['source']}, page {chunk['page']}]"
        parts.append(f"{label}\n{chunk['text']}")
    return "\n\n".join(parts)

def answer_question(question, top_k=5):
    """Retrieve relevant chunks and generate a grounded answer."""
    chunks=search(question, top_k=top_k)
    context=format_context(chunks)

    user_message=f"CONTEXT:\n{context}\n\nQUESTION: {question}"

    response=client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.1,
    )
    answer=response.choices[0].message.content
    return answer, chunks

if __name__ == "__main__":
    test_questions=[
        "What is photosynthesis?",
        "Who won FIFA World Cup in 2022?"
    ]
    for question in test_questions:
        print("="*60)
        print(f"Question: {question}")
        print("="*60)
        answer, chunks=answer_question(question)
        print(answer)
        print()