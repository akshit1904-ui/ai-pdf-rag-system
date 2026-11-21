"""
Module: chunker.py
Purpose: Split extracted document text into overlapping semantic chunks with metadata tracking.
"""

from typing import List, Dict, Union


def chunk_text(
    pages_data: List[Dict[str, Union[int, str]]],
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> List[Dict[str, Union[int, str]]]:
    """
    Splits page-level extracted text into smaller, overlapping chunks using a sliding window.

    Why Overlap?
    When text is split strictly at fixed boundaries, sentences and key concepts can be cut
    in half. Overlap ensures that context across boundaries is preserved in at least one chunk.

    Args:
        pages_data: List of dicts with 'page_number' and 'text' from extractor.py.
        chunk_size: Target character length per chunk (default: 500).
        chunk_overlap: Number of characters to overlap between adjacent chunks (default: 100).

    Returns:
        List of chunk dictionaries:
            - 'chunk_id': Global sequential chunk index (int)
            - 'page_number': Page where the chunk originated (int)
            - 'text': Chunk text content (str)
            - 'char_start': Start character position on the page (int)
            - 'char_end': End character position on the page (int)

    Raises:
        ValueError: If chunk_size <= 0, chunk_overlap < 0, or chunk_overlap >= chunk_size.
    """
    # 1. Parameter Validation
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive. Got: {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap cannot be negative. Got: {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})."
        )

    all_chunks: List[Dict[str, Union[int, str]]] = []
    global_chunk_id = 0
    stride = chunk_size - chunk_overlap

    # 2. Iterate through each page to maintain precise citation provenance
    for page in pages_data:
        page_num = page.get("page_number", 1)
        text = page.get("text", "").strip()

        # If a page contains no text (e.g. blank page or un-OCRed image), skip it
        if not text:
            continue

        text_len = len(text)

        # 3. If the page text is shorter than or equal to the chunk size, treat it as a single chunk
        if text_len <= chunk_size:
            all_chunks.append({
                "chunk_id": global_chunk_id,
                "page_number": page_num,
                "text": text,
                "char_start": 0,
                "char_end": text_len
            })
            global_chunk_id += 1
            continue

        # 4. Sliding Window Slicing
        start_idx = 0
        while start_idx < text_len:
            end_idx = min(start_idx + chunk_size, text_len)
            chunk_slice = text[start_idx:end_idx].strip()

            if chunk_slice:
                all_chunks.append({
                    "chunk_id": global_chunk_id,
                    "page_number": page_num,
                    "text": chunk_slice,
                    "char_start": start_idx,
                    "char_end": end_idx
                })
                global_chunk_id += 1

            # If we've reached the end of the text, break
            if end_idx >= text_len:
                break

            # Advance by stride (chunk_size - chunk_overlap)
            start_idx += stride

    return all_chunks
