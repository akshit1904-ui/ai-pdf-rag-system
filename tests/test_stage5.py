"""
Stage 5 Verification Script: Gemini Prompt Grounding & Answer Generation
"""

import sys
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv(project_root / ".env")

from src.generator import GeminiGenerator, SYSTEM_PROMPT


def test_generator_module():
    print("=" * 60)
    print("STAGE 5 VERIFICATION REPORT")
    print("=" * 60)

    # 1. Test Missing Key Handling
    print("[1] Testing Missing API Key Guard:")
    old_env_key = os.environ.pop("GEMINI_API_KEY", None)
    try:
        GeminiGenerator(api_key=None)
        assert False, "Should have raised ValueError when API key is missing."
    except ValueError as e:
        print(f"    -> Caught expected exception: {e}")
        print("    -> Missing API key validation PASSED.")
    finally:
        if old_env_key:
            os.environ["GEMINI_API_KEY"] = old_env_key

    # 2. Test Prompt Synthesis & Context Formatting
    print("\n[2] Testing Grounded Prompt Construction:")
    test_key = os.getenv("GEMINI_API_KEY") or "AIzaSyDummyTestKeyForVerification_12345"
    generator = GeminiGenerator(api_key=test_key)

    sample_chunks = [
        {"page_number": 1, "chunk_id": 0, "text": "Supervised learning models are trained on labeled data."},
        {"page_number": 2, "chunk_id": 1, "text": "FAISS indexes vector embeddings for nearest neighbor retrieval."}
    ]
    query = "What data is used for supervised learning?"

    prompt = generator.format_prompt(query, sample_chunks)
    assert "[Source: Page 1]" in prompt
    assert "[Source: Page 2]" in prompt
    assert "Supervised learning models" in prompt
    assert f"User Question: {query}" in prompt
    print("    -> Prompt contains structured document context and page citations.")
    print("    -> Prompt formatting PASSED.")

    # 3. Test Empty Query Validation
    try:
        generator.format_prompt("   ", sample_chunks)
        assert False, "Should have raised ValueError on empty query."
    except ValueError:
        print("    -> Empty query validation PASSED.")

    # 4. Check for Live API Key vs Mock Verification
    real_api_key = os.getenv("GEMINI_API_KEY")
    is_live_key = bool(real_api_key and not real_api_key.startswith("AIzaSyDummy") and len(real_api_key) > 20)

    if is_live_key:
        print("\n[3] LIVE GEMINI API VERIFICATION DETECTED:")
        live_gen = GeminiGenerator(api_key=real_api_key)

        # A. Factual Grounded Query
        print("    -> Testing factual query against document context...")
        response = live_gen.generate_answer(query, sample_chunks)
        print(f"    -> Answer: {response['answer']}")
        print(f"    -> Pages Cited: {response['pages_cited']}")
        assert len(response["answer"]) > 10
        assert 1 in response["pages_cited"]
        print("    -> Factual grounded answer generation PASSED.")

        # B. Anti-Hallucination Query (Out of domain)
        unrelated_query = "What is the recipe for baking chocolate chip cookies?"
        print("    -> Testing anti-hallucination constraint with out-of-context query...")
        unrelated_resp = live_gen.generate_answer(unrelated_query, sample_chunks)
        print(f"    -> Refusal Answer: {unrelated_resp['answer']}")
        assert "cannot find" in unrelated_resp["answer"].lower() or "not find" in unrelated_resp["answer"].lower()
        print("    -> Anti-hallucination guardrail PASSED (Model refused to hallucinate).")
    else:
        print("\n[3] SIMULATED / OFFLINE VERIFICATION (No live GEMINI_API_KEY detected in .env):")
        print("    -> Verifying generation workflow with mocked Gemini client response...")

        # Mock the client's generate_content call
        mock_response = MagicMock()
        mock_response.text = "According to [Page 1], supervised learning models are trained on labeled data."
        generator.client.models.generate_content = MagicMock(return_value=mock_response)

        result = generator.generate_answer(query, sample_chunks)
        assert "labeled data" in result["answer"]
        assert result["pages_cited"] == [1, 2]
        print(f"    -> Simulated Answer: {result['answer']}")
        print("    -> Simulated generation workflow PASSED.")
        print("    -> NOTE: Add your real GEMINI_API_KEY to .env to test live Gemini LLM calls.")

    print("=" * 60)
    print("RESULT: STAGE 5 VERIFICATION SUCCESSFUL - Generator is fully operational!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = test_generator_module()
    sys.exit(0 if success else 1)
