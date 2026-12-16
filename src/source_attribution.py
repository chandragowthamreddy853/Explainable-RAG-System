
import re
import numpy as np


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "to", "of", "in", "on", "at", "for", "and",
    "or", "using", "your", "their", "this", "that",
    "with", "from", "by", "it", "be", "as"
}


def generate_source_attribution(results):

    return [
        {
            "source": result["source"],
            "page_number": result["page_number"],
            "chunk_id": result["chunk_id"],
            "similarity_score": result["similarity_score"],
            "text": result["text"]
        }
        for result in results
    ]


def get_tokens(text):

    return re.findall(
        r"[a-z0-9]+(?:\.[0-9]+)*",
        text.lower()
    )


def clean_sentence(sentence):

    sentence = sentence.strip()

    sentence = re.sub(
        r"^\s*(?:\d+[\.\)]|[-*•])\s*",
        "",
        sentence
    )

    return sentence.strip()


def exact_evidence_match(sentence, evidence):

    sentence_tokens = get_tokens(
        clean_sentence(sentence)
    )

    evidence_tokens = get_tokens(evidence)

    if not sentence_tokens:
        return False

    length = len(sentence_tokens)

    return any(
        evidence_tokens[i:i + length] == sentence_tokens
        for i in range(len(evidence_tokens) - length + 1)
    )


def evidence_keyword_coverage(sentence, evidence):

    sentence_words = {
        word for word in get_tokens(
            clean_sentence(sentence)
        )
        if word not in STOP_WORDS
    }

    evidence_words = set(get_tokens(evidence))

    if not sentence_words:
        return 0.0

    matched_words = sentence_words.intersection(
        evidence_words
    )

    return len(matched_words) / len(sentence_words)


def split_into_sentences(answer):

    if not answer or not answer.strip():
        return []

    sentences = []

    for line in answer.strip().splitlines():

        line = line.strip()

        if not line:
            continue

        if re.match(
            r"^(to .+ follow these steps|here are the steps)",
            line,
            re.IGNORECASE
        ):
            continue

        if re.match(r"^\d+[\.\)]\s+", line):
            sentences.append(line)
            continue

        parts = re.split(
            r"(?<=[.!?])\s+",
            line
        )

        for part in parts:

            part = part.strip()

            if not part:
                continue

            if re.match(
                r"^verify all required\.?$",
                part,
                re.IGNORECASE
            ):
                continue

            sentences.append(part)

    return sentences


def select_citation_passages(
    matching_results,
    exact_found,
    score_margin=0.03
):

    if not matching_results:
        return []

    if exact_found:
        return [
            item for item in matching_results
            if item.get("exact_match", False)
        ]

    best_score = max(
        item["similarity_score"]
        for item in matching_results
    )

    return [
        item for item in matching_results
        if item["similarity_score"] >= best_score - score_margin
    ]


def highlight_answer_sentences(
    answer,
    results,
    model,
    threshold=0.30
):

    if not answer or not answer.strip() or not results:
        return []

    sentences = split_into_sentences(answer)

    if not sentences:
        return []

    evidence_texts = [
        result["text"]
        for result in results
    ]

    evidence_embeddings = model.encode(
        evidence_texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    evidence_embeddings = np.asarray(
        evidence_embeddings,
        dtype=np.float32
    )

    verification_data = []

    for sentence in sentences:

        cleaned_sentence = clean_sentence(sentence)

        exact_matches = []

        for result in results:

            if exact_evidence_match(
                cleaned_sentence,
                result["text"]
            ):

                matching_result = result.copy()
                matching_result["exact_match"] = True
                exact_matches.append(matching_result)

        if exact_matches:

            citations = select_citation_passages(
                exact_matches,
                exact_found=True
            )

            verification_data.append({
                "answer_sentence": sentence,
                "supported": True,
                "citation": " ".join(
                    f"[Source: {item['source']}, Page: {item['page_number']}]"
                    for item in citations
                )
            })

            continue

        sentence_embedding = model.encode(
            [cleaned_sentence],
            normalize_embeddings=True,
            show_progress_bar=False
        )

        sentence_embedding = np.asarray(
            sentence_embedding,
            dtype=np.float32
        )[0]

        similarity_scores = np.dot(
            evidence_embeddings,
            sentence_embedding
        )

        matching_results = []

        for index, result in enumerate(results):

            semantic_score = float(
                similarity_scores[index]
            )

            keyword_score = evidence_keyword_coverage(
                cleaned_sentence,
                result["text"]
            )

            matching_result = result.copy()
            matching_result["similarity_score"] = semantic_score
            matching_result["keyword_coverage"] = keyword_score

            if (
                semantic_score >= threshold
                and keyword_score >= 0.60
            ):
                matching_results.append(matching_result)

        matching_results.sort(
            key=lambda item: (
                item["keyword_coverage"],
                item["similarity_score"]
            ),
            reverse=True
        )

        if not matching_results:

            verification_data.append({
                "answer_sentence": sentence,
                "supported": False,
                "citation": "Evidence not verified"
            })

            continue

        best_result = matching_results[0]

        verification_data.append({
            "answer_sentence": sentence,
            "supported": True,
            "citation": (
                f"[Source: {best_result['source']}, "
                f"Page: {best_result['page_number']}]"
            )
        })

    return verification_data
