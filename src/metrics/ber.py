def bit_error_rate(original_text, extracted_text):
    if len(original_text) == 0:
        return 1.0

    # make equal length
    L = min(len(original_text), len(extracted_text))

    errors = sum(1 for i in range(L) if original_text[i] != extracted_text[i])
    return errors / max(1, L)
