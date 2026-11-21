"""
Module: generator.py
Purpose: Integrate with the Gemini API to generate factual, context-grounded answers.
"""

import os
from typing import List, Dict, Any, Optional
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()


SYSTEM_PROMPT = """You are an expert AI assistant answering questions strictly based on the provided PDF document context.

Operational Rules:
1. Answer the user's question using ONLY the facts and statements directly provided in the Context below.
2. If the context does not contain enough information to answer the question, clearly state:
   "I cannot find the answer in the provided document."
3. Do NOT extrapolate, speculate, or utilize pre-trained knowledge that is not supported by the context.
4. When stating facts, cite the source page numbers as provided in the context (e.g., "[Page 1]" or "[Page 2]").
5. Keep your answer concise, professional, and directly addressing the query."""


class GeminiGenerator:
    """
    Handles prompt synthesis, context grounding, and generation using Google Gemini.
    """

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        """
        Initializes the Gemini client.

        Args:
            api_key: Optional Gemini API key. Defaults to GEMINI_API_KEY environment variable.
            model_name: Optional model identifier. Defaults to 'gemini-2.5-flash'.
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please provide it as an argument or set it in your .env file."
            )

        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.client = genai.Client(api_key=self.api_key)

    def format_prompt(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
        """
        Formats retrieved document chunks and the user query into a grounded context prompt.

        Args:
            query: The user's question string.
            context_chunks: List of retrieved chunk dictionaries from VectorStore.search().

        Returns:
            Formatted prompt string ready for inference.
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not context_chunks or len(context_chunks) == 0:
            formatted_context = "No relevant context was found in the document."
        else:
            context_blocks = []
            for c in context_chunks:
                page_num = c.get("page_number", "Unknown")
                chunk_text = c.get("text", "").strip()
                context_blocks.append(f"[Source: Page {page_num}]\n{chunk_text}")
            formatted_context = "\n\n---\n\n".join(context_blocks)

        prompt = f"""Context from Document:
=========================
{formatted_context}
=========================

User Question: {query.strip()}

Grounded Answer:"""
        return prompt

    def generate_answer(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        temperature: float = 0.2
    ) -> Dict[str, Any]:
        """
        Sends the grounded context prompt to the Gemini LLM and returns the generated answer.

        Args:
            query: The user's question.
            context_chunks: Retrieved chunks from vector search.
            temperature: Sampling temperature (default: 0.2 for low hallucination/high factuality).

        Returns:
            Dictionary containing:
                - 'answer': Generated answer string (str)
                - 'sources': List of source citations used in the prompt (List[Dict])
                - 'model': Name of the model used (str)

        Raises:
            RuntimeError: If the Gemini API call fails due to invalid keys, network, or quota.
        """
        prompt = self.format_prompt(query, context_chunks)

        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=SYSTEM_PROMPT
        )

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config
            )

            answer_text = response.text.strip() if response.text else "No response generated."

            # Structure unique citations
            sources = []
            seen_pages = set()
            for c in context_chunks:
                p = c.get("page_number", 1)
                sources.append({
                    "page_number": p,
                    "chunk_id": c.get("chunk_id"),
                    "snippet": c.get("text", "")[:120] + "..."
                })
                seen_pages.add(p)

            return {
                "answer": answer_text,
                "sources": sources,
                "pages_cited": sorted(list(seen_pages)),
                "model": self.model_name
            }

        except Exception as e:
            error_msg = str(e)
            if "API_KEY_INVALID" in error_msg or "400" in error_msg:
                raise RuntimeError(
                    f"Gemini API Key Error: The provided key is invalid. Please verify your GEMINI_API_KEY. Details: {e}"
                )
            elif "RESOURCE_EXHAUSTED" in error_msg or "429" in error_msg:
                raise RuntimeError(
                    f"Gemini API Quota Exceeded: Rate limit reached. Details: {e}"
                )
            else:
                raise RuntimeError(f"Gemini API Generation Error: {e}")
