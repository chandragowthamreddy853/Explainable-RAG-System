
import re
import os
from groq import Groq


def generate_answer(question, context):

    if not context or not context.strip():
        return (
            "The answer is not available "
            "in the uploaded document."
        )

    prompt = f"""
You are a document-based question answering assistant.

STRICT RULES:

1. Use only the supplied PDF evidence.
2. Do not use outside knowledge.
3. Do not invent missing information.
4. Give a clear and direct answer.
5. Use numbered steps for procedures.
6. Avoid unnecessary introductions.
7. Never complete an unfinished PDF sentence by guessing.
8. Exclude incomplete fragments such as:
   "Verify all required information."
9. Include only complete instructions supported by the evidence.
10. If the answer is unavailable, respond exactly:
    The answer is not available in the uploaded document.

PDF EVIDENCE:

{context}

QUESTION:

{question}

ANSWER:
"""

    try:

        api_key = os.environ.get("GROQ_API_KEY")

        if not api_key:
            return "Answer generation error: GROQ_API_KEY is not configured."

        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0
        )

        answer = (
            response.choices[0].message.content or ""
        ).strip()

        if not answer:
            return (
                "The answer is not available "
                "in the uploaded document."
            )

        # Remove incomplete PDF instruction fragments.
        cleaned_lines = []

        for line in answer.splitlines():

            cleaned_line = line.strip()

            if re.match(
                r"^\s*(?:\d+[\.\)]\s*)?verify all required\b",
                cleaned_line,
                re.IGNORECASE
            ):
                continue

            cleaned_lines.append(line)

        answer = "\n".join(cleaned_lines).strip()

        if not answer:
            return (
                "The answer is not available "
                "in the uploaded document."
            )

        return answer

    except Exception as error:

        return f"Answer generation error: {error}"
