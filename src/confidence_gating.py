
def apply_confidence_gate(results, threshold=0.50):

    accepted_results = []
    rejected_results = []

    for result in results:

        score = result["combined_score"]

        if score >= threshold:
            accepted_results.append(result)
        else:
            rejected_results.append(result)

    return accepted_results, rejected_results
