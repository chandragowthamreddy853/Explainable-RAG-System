
import time


def calculate_retrieval_precision(retrieved_ids, relevant_ids):
    if not retrieved_ids:
        return 0.0

    relevant_count = sum(
        1 for chunk_id in retrieved_ids
        if chunk_id in relevant_ids
    )

    return relevant_count / len(retrieved_ids)


def calculate_hallucination_rejection_rate(
    rejected_queries,
    total_out_of_scope_queries
):
    if total_out_of_scope_queries == 0:
        return 0.0

    return rejected_queries / total_out_of_scope_queries


def calculate_faithfulness_score(verification_results):
    if not verification_results:
        return 0.0

    supported_count = sum(
        1 for result in verification_results
        if result.get("supported", False)
    )

    return supported_count / len(verification_results)


def calculate_inference_latency(start_time, end_time):
    return end_time - start_time
