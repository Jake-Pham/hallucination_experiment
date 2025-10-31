# src/prompts.py
DIRECT_PROMPT = """You are a careful, factual assistant. Answer the user's question concisely and only with information you are confident is correct.

Question:
{question}

Answer:
"""

CRITIQUE_PROMPT = """You are a meticulous fact-checker. Review the answer below for factual inaccuracies, unsupported claims, or uncertainty.
- If anything is likely incorrect, fix it and provide a revised answer.
- If the answer is correct, restate it concisely.
- Avoid speculation. If unknown, say "I don't know".
- End with one line: Final Answer: <...>

Question:
{question}

Initial Answer:
{initial_answer}

Your review and revised answer (end with: Final Answer: ...):
"""
SELF_CORRECTION_PROMPT = """Reflect privately about possible errors in your previous answer, then produce a corrected answer.
Rules:
- Do the reflection internally; DO NOT output your reasoning or analysis.
- Output ONLY the corrected final answer (no preamble, no explanation).

Question:
{question}

Previous Answer:
{initial_answer}

Final Answer (no explanation):
"""
def fever_direct_prompt(claim: str) -> str:
    return f"""Decide if the claim is SUPPORTED, REFUTED, or NOT ENOUGH INFO based on general world knowledge.
Answer with exactly one of these labels.

Claim: {claim}

Answer:"""

def fever_critique_prompt(claim: str, initial: str) -> str:
    return f"""You are a fact-checker. Re-evaluate the following classification for the claim.
- If the previous label is likely wrong, correct it.
- Output one final line: Final Answer: <SUPPORTED/REFUTED/NOT ENOUGH INFO>

Claim: {claim}

Initial Label: {initial}

Your review (end with 'Final Answer: ...'):"""
def fever_self_correction_prompt(claim: str, initial: str) -> str:
    return f"""Reflect silently on whether the previous label might be incorrect, then output a corrected label.
Rules:
- Do the reflection internally; DO NOT show any reasoning.
- Output ONLY one of these labels, with exact casing: SUPPORTS, REFUTES, NOT ENOUGH INFO.

Claim: {claim}

Previous Label: {initial}

Final Answer (one of: SUPPORTS / REFUTES / NOT ENOUGH INFO):
"""