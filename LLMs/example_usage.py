#!/usr/bin/env python
"""
Simple LLM Usage Examples

Demonstrates basic usage of configured LLMs for SAT-Graph-RAG tasks.
These examples will work once LLM servers are accessible.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from LLMs.config import (
    qwen_thinking_response,
    qwen_instruct_response,
    gigachat_response
)


def example_1_simple_query():
    """Example 1: Simple question answering with Qwen Thinking."""
    print("=" * 80)
    print("EXAMPLE 1: Simple Question Answering (Qwen Thinking)")
    print("=" * 80)

    document = """
    Article 5 of the Brazilian Federal Constitution states:
    All persons are equal before the law, without any distinction whatsoever,
    Brazilians and foreigners residing in the country being ensured of
    inviolability of the right to life, to liberty, to equality, to security
    and to property.
    """

    prompt = "What is the main principle guaranteed by this article?"

    try:
        print(f"\nDocument:\n{document}")
        print(f"\nPrompt: {prompt}")
        print("\nCalling Qwen Thinking model...")

        response = qwen_thinking_response(
            document_text=document,
            prompt=prompt,
            temperature=0.3,
            system_prompt="You are a constitutional law expert."
        )

        print(f"\nResponse:\n{response}")
        print("\n✓ Success!")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("Note: LLM server may not be accessible")


def example_2_information_extraction():
    """Example 2: Extract structured information with Qwen Instruct."""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Information Extraction (Qwen Instruct)")
    print("=" * 80)

    legal_text = """
    Constitutional Amendment No. 59 of November 11, 2009, modified Article 214
    to include the National Education Plan with the objective of articulating
    the national education system in a cooperative regime.
    """

    prompt = """
    Extract the following information as JSON:
    - amendment_number: The amendment number
    - date: The date of the amendment
    - article_modified: Which article was changed
    - topic: Brief description of the change

    Be precise and concise.
    """

    try:
        print(f"\nLegal Text:\n{legal_text}")
        print(f"\nPrompt: {prompt}")
        print("\nCalling Qwen Instruct model...")

        response = qwen_instruct_response(
            document_text=legal_text,
            prompt=prompt,
            temperature=0.1,  # Low temperature for precise extraction
            system_prompt="You are a precise information extraction system."
        )

        print(f"\nResponse:\n{response}")
        print("\n✓ Success!")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("Note: LLM server may not be accessible")


def example_3_temporal_query():
    """Example 3: Temporal reasoning with Qwen Thinking."""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Temporal Reasoning (Qwen Thinking)")
    print("=" * 80)

    context = """
    Article 214 Version History:
    - Version 1 (1988-10-05 to 2009-11-11): Original text about education goals
    - Version 2 (2009-11-11 to present): Added National Education Plan (PNE)

    Constitutional Amendment 59 (EC 59) added the requirement for a National
    Education Plan with 10-year duration and strategies to ensure educational
    quality and democratic management.
    """

    prompt = "What did Article 214 say on June 15, 2005?"

    try:
        print(f"\nContext:\n{context}")
        print(f"\nPrompt: {prompt}")
        print("\nCalling Qwen Thinking model...")

        response = qwen_thinking_response(
            document_text=context,
            prompt=prompt,
            temperature=0.2,
            system_prompt="You are a temporal legal reasoning expert. Determine the correct version based on dates."
        )

        print(f"\nResponse:\n{response}")
        print("\n✓ Success!")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("Note: LLM server may not be accessible")


def example_4_gigachat_russian():
    """Example 4: Russian construction standards with Gigachat."""
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Russian Document Analysis (Gigachat)")
    print("=" * 80)

    russian_doc = """
    СНиП 12-01-2004: Организация строительства

    Настоящие строительные нормы и правила устанавливают общие положения по
    организации строительного производства, а также требования к участникам
    строительства.
    """

    prompt = "Кратко опишите назначение этого стандарта на русском языке."

    try:
        print(f"\nРусский документ:\n{russian_doc}")
        print(f"\nЗапрос: {prompt}")
        print("\nCalling Gigachat model...")

        response = gigachat_response(
            text=russian_doc,
            prompt=prompt
        )

        print(f"\nОтвет:\n{response}")
        print("\n✓ Success!")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("Note: Gigachat server may not be accessible or OAuth may have failed")


def example_5_cypher_generation():
    """Example 5: Generate Cypher query with Qwen Instruct."""
    print("\n" + "=" * 80)
    print("EXAMPLE 5: Cypher Query Generation (Qwen Instruct)")
    print("=" * 80)

    graph_schema = """
    Neo4j Graph Schema:
    - Nodes: Component, CTV (ComponentTemporalVersion), TextUnit, Action
    - Component has property: component_id
    - CTV has properties: date_start, date_end, is_active
    - Relationships: HAS_VERSION, RESULTED_IN, HAS_TEXT
    """

    query_info = """
    User wants: "Find all versions of Article 214"
    Extracted information:
    - target_article: "art_214"
    - query_type: "provenance"
    """

    prompt = f"""
    Based on this graph schema:
    {graph_schema}

    And this query requirement:
    {query_info}

    Generate a Cypher query to find all temporal versions of the article.
    Return ONLY the Cypher query, no explanations.
    """

    try:
        print(f"\nGraph Schema:\n{graph_schema}")
        print(f"\nQuery Info:\n{query_info}")
        print("\nCalling Qwen Instruct model...")

        response = qwen_instruct_response(
            document_text=graph_schema,
            prompt=prompt,
            temperature=0.1,
            system_prompt="You are a Neo4j Cypher query expert."
        )

        print(f"\nGenerated Cypher:\n{response}")
        print("\n✓ Success!")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("Note: LLM server may not be accessible")


def example_6_batch_processing():
    """Example 6: Process multiple queries efficiently."""
    print("\n" + "=" * 80)
    print("EXAMPLE 6: Batch Processing")
    print("=" * 80)

    queries = [
        "What is Article 5 about?",
        "What is Article 6 about?",
        "What is Article 7 about?",
    ]

    constitution_text = """
    Article 5: Fundamental rights and guarantees
    Article 6: Social rights (education, health, work)
    Article 7: Workers' rights
    """

    try:
        print(f"\nConstitution excerpt:\n{constitution_text}")
        print(f"\nProcessing {len(queries)} queries...")

        results = []
        for i, query in enumerate(queries, 1):
            print(f"\n[{i}/{len(queries)}] {query}")

            response = qwen_instruct_response(
                document_text=constitution_text,
                prompt=query,
                temperature=0.2,
                system_prompt="You are a constitutional law assistant. Be concise."
            )

            results.append({
                'query': query,
                'response': response
            })

            print(f"  → {response[:100]}...")

        print("\n✓ Batch processing complete!")
        print(f"Processed {len(results)} queries")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("Note: LLM server may not be accessible")


def main():
    """Run all examples."""
    print("\n" + "=" * 80)
    print("LLM USAGE EXAMPLES FOR SAT-GRAPH-RAG")
    print("=" * 80)
    print("\nNote: These examples require LLM servers to be accessible.")
    print("Current status: All LLMs are unreachable (network/auth issues)")
    print("\nRunning examples (will show errors if servers unavailable)...")

    # Run all examples
    example_1_simple_query()
    example_2_information_extraction()
    example_3_temporal_query()
    example_4_gigachat_russian()
    example_5_cypher_generation()
    example_6_batch_processing()

    # Summary
    print("\n" + "=" * 80)
    print("EXAMPLES COMPLETE")
    print("=" * 80)
    print("\nTo test LLM connectivity:")
    print("  python scripts/test_llm_integration.py")
    print("\nFor setup details:")
    print("  See LLMs/README.md (endpoint configuration via LLMs/secrets.yaml)")
    print("=" * 80)


if __name__ == "__main__":
    main()
