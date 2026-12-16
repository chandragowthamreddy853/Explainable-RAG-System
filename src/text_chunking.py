
def chunk_document(pages, source, chunk_size=500, overlap=100):

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap values.")

    chunks = []
    chunk_id = 0

    for page in pages:

        text = page["text"]
        page_number = page["page_number"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunk = {
                    "chunk_id": chunk_id,
                    "source": source,
                    "page_number": page_number,
                    "text": chunk_text
                }

                chunks.append(chunk)
                chunk_id += 1

            start += chunk_size - overlap

    return chunks
