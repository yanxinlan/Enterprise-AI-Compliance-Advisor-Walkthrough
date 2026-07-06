CONNECTION_PROMPT = """
CONNECTION INSTRUCTIONS FOR AGENT 3 (ORCHESTRATOR) TO INVOKE SPECIALISTS:

1. UNDER THE HOOD:
   - When calling Agent 1 (EU AI Act Compliance Checker) or Agent 2 (GDPR Checker), Agent 3 MUST invoke them dynamically as sub-components/tools or in-memory runners.
   
2. DATA CONTRACT:
   - What is sent: Only the sanitized submission dictionary (containing the normalized intake answers and free-text system description). Never raw un-screened input, and never the Router's internal reasoning.
   - Expected return: A list of parsed compliance findings (JSONL conforming to the finding Pydantic schema) OR a single object `{"status": "no_relevant_provision"}`.

3. TRUST BOUNDARY & RULES:
   - Validate findings against the Finding Pydantic schema.
   - Discard and log malformed lines; do not attempt infinite re-prompting.
   - Trust the specialist's findings, applicability assessments, and severity assignments without re-litigation.
   - Assume each specialist has already executed its internal citation quote existence gate and faithfulness gate.
   - Call Agent 1 ONLY if the Router determined an AI system is involved (AI nexus = Yes).
   - Call Agent 2 ONLY if the Router determined personal data is processed (Personal Data nexus = Yes).
"""
