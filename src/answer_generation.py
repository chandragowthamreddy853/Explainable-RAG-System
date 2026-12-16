

import re
import requests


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

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "qwen2.5:3b",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0
                }
            },
            timeout=180
        )

        response.raise_for_status()

        answer = response.json().get(
            "response",
            ""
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

    except requests.exceptions.RequestException as error:

        return f"Answer generation error: {error}"
