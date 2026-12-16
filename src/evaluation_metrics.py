
def calculate_retrieval_precision(retrieved_results, relevant_chunk_ids):
    """
    Precision@K = relevant retrieved passages / all retrieved passages.
    """
    if not retrieved_results:
        return None

    relevant_ids = set(relevant_chunk_ids)

    relevant_count = sum(
        1 for result in retrieved_results
        if result["chunk_id"] in relevant_ids
    )

    return relevant_count / len(retrieved_results)


def calculate_hallucination_rejection_rate(test_results):
    """
    Correctly rejected out-of-scope questions / all out-of-scope questions.
    Each item must contain:
    expected_out_of_scope and rejected.
    """
    out_of_scope_tests = [
        item for item in test_results
        if item["expected_out_of_scope"]
    ]

    if not out_of_scope_tests:
        return None

    correct_rejections = sum(
        1 for item in out_of_scope_tests
        if item["rejected"]
    )

    return correct_rejections / len(out_of_scope_tests)


def calculate_faithfulness_score(verification_results):
    """
    Supported answer sentences / all answer sentences.
    """
    if not verification_results:
        return None

    supported_count = sum(
        1 for item in verification_results
        if item["supported"]
    )

    return supported_count / len(verification_results)


def calculate_latency_statistics(latency_values):
    """
    Calculate average, minimum, maximum and median latency.
    Values must be in seconds.
    """
    if not latency_values:
        return None

    values = sorted(latency_values)
    count = len(values)

    middle = count // 2

    if count % 2 == 0:
        median = (values[middle - 1] + values[middle]) / 2
    else:
        median = values[middle]

    return {
        "average": sum(values) / count,
        "minimum": values[0],
        "maximum": values[-1],
        "median": median,
        "runs": count
    }
