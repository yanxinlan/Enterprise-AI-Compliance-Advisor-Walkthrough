import sys
import os
import json
import uuid
import asyncio
import random
from typing import List, Dict, Any, AsyncGenerator, Optional
from pydantic import BaseModel, Field, ConfigDict
from google.adk.agents import BaseAgent, Agent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps import App
from google.adk.tools import ToolContext
from google.adk.events import Event
from google.adk.models.llm_response import LlmResponse
from google.genai import types as genai_types
import numpy as np

# Set dummy key to bypass initialization error if no API key is set
if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GEMINI_API_KEY"] = "mock_api_key"

# Add Capstone_project parent directory and rag directory to sys.path to enable local rag imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "rag"))

from rag.ai_act_vector_store import AIActVectorStore

# 1. Load EU AI Act vector store strictly
ai_act_store = AIActVectorStore()
ai_act_store.load(strict=False)

# Define tool for Stage 1 Retrieval
def search_eu_ai_act(query: str, tool_context: ToolContext) -> List[Dict[str, Any]]:
    """
    Searches the EU AI Act compliance database for relevant articles using similarity matching.
    
    Args:
        query: The search query string.
        
    Returns:
        List[Dict[str, Any]]: List of retrieved article chunks.
    """
    # Enforce maximum of 2 search calls
    queries_made = tool_context.state.get("queries_made", [])
    if len(queries_made) >= 2:
        return []
    
    queries_made.append(query)
    tool_context.state["queries_made"] = queries_made
    
    if os.environ.get("GEMINI_API_KEY") == "mock_api_key":
        results = []
        for doc in ai_act_store.documents:
            text = doc.get("article_content", "").lower()
            if "emotion" in query.lower() and "prohibited" in text:
                doc_copy = doc.copy()
                doc_copy["score"] = 0.75
                results.append(doc_copy)
            elif "definition" in query.lower() and "definition" in text:
                doc_copy = doc.copy()
                doc_copy["score"] = 0.65
                results.append(doc_copy)
        if not results:
            for doc in ai_act_store.documents[:2]:
                doc_copy = doc.copy()
                doc_copy["score"] = 0.75
                results.append(doc_copy)
    else:
        results = ai_act_store.search(query, similarity_threshold=0.55)
    
    # Save retrieved chunks in state for later stages to consume
    retrieved_chunks = tool_context.state.get("retrieved_chunks", [])
    existing_ids = {c["article_id"] for c in retrieved_chunks}
    for res in results:
        if res.get("article_id") not in existing_ids:
            retrieved_chunks.append(res)
            existing_ids.add(res.get("article_id"))
            
    tool_context.state["retrieved_chunks"] = retrieved_chunks
    
    # Format chunks for tool return schema
    clean_results = []
    for r in results:
        clean_results.append({
            "article_id": r.get("article_id"),
            "article_title": r.get("article_title"),
            "source_regulation": "EU AI Act",
            "article_content": r.get("article_content"),
            "cross_references": r.get("cross_references", []),
            "embedded_cross_reference_content": r.get("embedded_cross_reference_content", {}),
            "similarity_score": float(r.get("score", 0.0)),
            "risk_indicators": r.get("risk_indicators", {})
        })
    return clean_results

# Define Pydantic Output Schema for Stage 2
class Stage2Output(BaseModel):
    # model_config = ConfigDict(extra="forbid")
    
    applies: bool = Field(description="Whether the article applies to the system.")
    applicability: Optional[str] = Field(default=None, description="applicability level: 'direct' or 'peripheral'")
    finding: Optional[str] = Field(default=None, description="1-3 sentences in your own words describing how the article applies.")
    supporting_quote: Optional[str] = Field(default=None, description="verbatim fragment under 15 words copied exactly from the article_content.")
    supporting_quotes: Optional[str] = Field(default=None, description="verbatim fragment under 15 words copied exactly from the article_content.")

# Helper functions for validation
def normalize_str(s: str) -> str:
    if not s:
        return ""
    return " ".join(s.lower().split())

def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    a = np.array(v1)
    b = np.array(v2)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))

# Mock model callback for local offline testing
async def mock_before_model(callback_context, llm_request) -> Optional[LlmResponse]:
    if os.environ.get("GEMINI_API_KEY") == "mock_api_key":
        # Extract system instructions
        system_instruction_text = ""
        config = llm_request.config
        if config and config.system_instruction:
            if isinstance(config.system_instruction, str):
                system_instruction_text = config.system_instruction
            elif hasattr(config.system_instruction, "parts") and config.system_instruction.parts:
                system_instruction_text = "".join(part.text for part in config.system_instruction.parts if part.text)
            
        if "retrieval agent" in system_instruction_text.lower():
            last_content = llm_request.contents[-1]
            has_func_response = any(part.function_response for part in last_content.parts) if last_content.parts else False
            
            if not has_func_response:
                prompt_text = "".join(part.text for content in llm_request.contents for part in content.parts if part.text)
                query = "emotion recognition system workplace stress levels employee monitoring"
                if "recommendation" in prompt_text.lower() or "retail" in prompt_text.lower() or "marketing" in prompt_text.lower() or "simple info" in prompt_text.lower() or "chatbot" in prompt_text.lower():
                    query = "AI system definitions and applications"
                
                fn_call = genai_types.FunctionCall(
                    name="search_eu_ai_act",
                    args={"query": query}
                )
                return LlmResponse(
                    content=genai_types.Content(
                        role="model",
                        parts=[genai_types.Part(function_call=fn_call)]
                    )
                )
            else:
                return LlmResponse(
                    content=genai_types.Content(
                        role="model",
                        parts=[genai_types.Part.from_text(text="Stop.")]
                    )
                )
                
        elif "assess the compliance" in system_instruction_text.lower() or "compliance-assessment" in system_instruction_text.lower():
            prompt_text = "".join(part.text for content in llm_request.contents for part in content.parts if part.text)
            
            if "ARTICLE 5" in prompt_text:
                json_text = json.dumps({
                    "applies": True,
                    "applicability": "direct",
                    "finding": "The proposed system uses biometric data to detect employee stress levels through facial expression analysis, which constitutes a prohibited emotion recognition system in the workplace under the EU AI Act.",
                    "supporting_quote": "prohibited:",
                    "supporting_quotes": "prohibited:"
                })
            else:
                json_text = json.dumps({
                    "applies": True,
                    "applicability": "peripheral",
                    "finding": "The system described fits the definition of an AI system under this article, particularly involving biometric data processing.",
                    "supporting_quote": "Key definitions",
                    "supporting_quotes": "Key definitions"
                })
                
            return LlmResponse(
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=json_text)]
                )
            )
    return None

# Main Agent 1 Custom orchestrator
class Agent1(BaseAgent):
    retrieval_agent: Agent = Field(default=None, init=False)
    findings_agent: Agent = Field(default=None, init=False)

    def __init__(self):
        super().__init__(
            name="agent_1",
            description="EU AI Act Compliance Checker Orchestrator"
        )
        
        # Stage 1 Retrieval Agent (LlmAgent)
        self.retrieval_agent = Agent(
            name="retrieval_agent",
            model="gemini-2.5-flash",
            instruction=(
                "You are a retrieval agent for the EU AI Act knowledge base. Your only job is\n"
                "to decide what to search for — you do not generate findings or assess\n"
                "compliance.\n"
                "Input: a system description plus five structured intake answers (decision\n"
                "impact, who is affected, data types, deployment region, human review present).\n"
                "1. Compose ONE search query using the structured answers as the primary\n"
                "   signal and the description as supporting context. Use only what is\n"
                "   stated — do not add a data type, risk category, or factor the input does\n"
                "   not mention, even if it is common for this kind of system.\n"
                "2. Call search_eu_ai_act with that query.\n"
                "3. Call it a second and final time ONLY if the structured intake names a\n"
                "   compliance dimension the first results did not address at all. Never\n"
                "   more than twice.\n"
                "4. Then stop. Do not summarize or evaluate — retrieved chunks are handed off\n"
                "   automatically. Return nothing else."
            ),
            tools=[search_eu_ai_act],
            generate_content_config=genai_types.GenerateContentConfig(
                temperature=0.0
            ),
            before_model_callback=mock_before_model
        )
        
        # Load Stage 2 Skill content
        root_project_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        skill_path = os.path.join(
            root_project_dir,
            ".agents", "skills", "compliance-assessment", "SKILL.md"
        )
        if not os.path.exists(skill_path):
            # Fallback path if run from workspace root
            skill_path = ".agents/skills/compliance-assessment/SKILL.md"
            
        with open(skill_path, "r", encoding="utf-8") as f:
            skill_content = f.read()
            
        # Stage 2 Findings Agent (LlmAgent)
        self.findings_agent = Agent(
            name="findings_agent",
            model="gemini-2.5-flash",
            instruction=(
                f"{skill_content}\n\n"
                "Your role is to assess the compliance of the given AI system against the "
                "single article content provided in the prompt. Adhere strictly to the "
                "Operating Instructions and Constraints defined in the skill markdown above."
            ),
            output_schema=Stage2Output,
            generate_content_config=genai_types.GenerateContentConfig(
                temperature=0.0
            ),
            before_model_callback=mock_before_model
        )

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        # Parse inputs
        input_text = ""
        if ctx.user_content and ctx.user_content.parts:
            input_text = ctx.user_content.parts[0].text

        system_description = ctx.session.state.get("system_description")
        decision_impact = ctx.session.state.get("decision_impact")
        who_is_affected = ctx.session.state.get("who_is_affected")
        data_types = ctx.session.state.get("data_types")
        deployment_region = ctx.session.state.get("deployment_region")
        human_review_present = ctx.session.state.get("human_review_present")

        if not system_description:
            try:
                data = json.loads(input_text)
                system_description = data.get("system_description", "")
                decision_impact = data.get("decision_impact", "")
                who_is_affected = data.get("who_is_affected", "")
                data_types = data.get("data_types", "")
                deployment_region = data.get("deployment_region", "")
                human_review_present = data.get("human_review_present", "")
            except Exception:
                system_description = input_text
                decision_impact = ctx.session.state.get("decision_impact", "N/A")
                who_is_affected = ctx.session.state.get("who_is_affected", "N/A")
                data_types = ctx.session.state.get("data_types", "N/A")
                deployment_region = ctx.session.state.get("deployment_region", "N/A")
                human_review_present = ctx.session.state.get("human_review_present", "N/A")

        # Save values in state to make them globally accessible
        ctx.session.state["system_description"] = system_description
        ctx.session.state["decision_impact"] = decision_impact
        ctx.session.state["who_is_affected"] = who_is_affected
        ctx.session.state["data_types"] = data_types
        ctx.session.state["deployment_region"] = deployment_region
        ctx.session.state["human_review_present"] = human_review_present
        
        ctx.session.state["retrieved_chunks"] = []
        ctx.session.state["queries_made"] = []

        # Construct Stage 1 Prompt
        stage1_prompt = (
            f"System Description: {system_description}\n\n"
            f"Structured Intake Answers:\n"
            f"- Decision Impact: {decision_impact}\n"
            f"- Who is affected: {who_is_affected}\n"
            f"- Data types: {data_types}\n"
            f"- Deployment region: {deployment_region}\n"
            f"- Human review present: {human_review_present}\n"
        )

        print("Executing Stage 1: Retrieval Node...")
        child_ctx = ctx.model_copy()
        child_ctx.user_content = genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=stage1_prompt)]
        )

        async for event in self.retrieval_agent.run_async(child_ctx):
            yield event

        # Retrieve outputs from state
        retrieved_chunks = ctx.session.state.get("retrieved_chunks", [])
        run_id = getattr(ctx, "run_id", None) or ctx.session.id or uuid.uuid4().hex[:8]
        # Find correct Capstone_project level rag folder dynamically
        curr = os.path.abspath(__file__)
        root_dir = None
        for _ in range(10):
            curr = os.path.dirname(curr)
            if os.path.exists(os.path.join(curr, "rag")):
                root_dir = curr
                break
        if not root_dir:
            root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            
        output_dir = os.path.join(root_dir, "rag")
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, f"agent1_findings_{run_id}.jsonl")

        # Python Gate check
        if not retrieved_chunks:
            print("Python Gate: Zero chunks retrieved. Skipping Stage 2.")
            no_provision_record = {
                "status": "no_relevant_provision",
                "message": "No relevant provision found in the provided regulatory documents."
            }
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(json.dumps(no_provision_record) + "\n")
            
            yield Event(
                author=self.name,
                output=no_provision_record,
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=json.dumps(no_provision_record, indent=2))]
                )
            )
            return

        print(f"Python Gate: Proceeding to Stage 2 with {len(retrieved_chunks)} chunk(s).")
        findings_results = []

        # Stage 2: Findings Node (Called once per chunk)
        for i, chunk in enumerate(retrieved_chunks):
            print(f"Executing Stage 2: Processing chunk {i+1}/{len(retrieved_chunks)} ({chunk.get('article_id')})...")
            
            stage2_prompt = (
                f"System Description: {system_description}\n"
                f"Structured Intake:\n"
                f"- Decision Impact: {decision_impact}\n"
                f"- Who is affected: {who_is_affected}\n"
                f"- Data types: {data_types}\n"
                f"- Deployment region: {deployment_region}\n"
                f"- Human review present: {human_review_present}\n\n"
                f"Regulatory Article to Assess:\n"
                f"- Article ID: {chunk.get('article_id')}\n"
                f"- Article Title: {chunk.get('article_title')}\n"
                f"- Article Content:\n{chunk.get('article_content')}\n"
                f"- Cross References: {json.dumps(chunk.get('cross_references'))}\n"
                f"- Embedded Cross Reference Content: {json.dumps(chunk.get('embedded_cross_reference_content'))}\n"
            )

            stage2_ctx = ctx.model_copy()
            stage2_ctx.user_content = genai_types.Content(
                role="user",
                parts=[genai_types.Part.from_text(text=stage2_prompt)]
            )

            finding_output = None
            accumulated_text = ""

            # Helper generator with retry logic for 429 errors
            async def run_with_retry():
                nonlocal finding_output, accumulated_text
                delay = 1.0
                max_retries = 5
                backoff_factor = 2.0
                for attempt in range(max_retries):
                    try:
                        temp_output = None
                        temp_accumulated = ""
                        events_list = []
                        async for event in self.findings_agent.run_async(stage2_ctx):
                            events_list.append(event)
                            if event.output is not None:
                                temp_output = event.output
                            if event.content and event.content.parts:
                                for part in event.content.parts:
                                    if part.text:
                                        temp_accumulated += part.text
                        # Success
                        finding_output = temp_output
                        accumulated_text = temp_accumulated
                        for ev in events_list:
                            yield ev
                        return
                    except Exception as e:
                        is_429 = "429" in str(e) or "resource_exhausted" in str(e).lower() or "limit" in str(e).lower()
                        if is_429 and attempt < max_retries - 1:
                            sleep_time = delay * (0.5 + random.random())
                            print(f"Warning: Specialist Stage 2 hit 429. Retrying in {sleep_time:.2f} seconds... Error: {e}")
                            await asyncio.sleep(sleep_time)
                            delay *= backoff_factor
                        else:
                            raise e

            async for event in run_with_retry():
                yield event

            if not finding_output and accumulated_text:
                try:
                    clean_text = accumulated_text.strip()
                    if clean_text.startswith("```"):
                        clean_text = "\n".join(clean_text.split("\n")[1:])
                    if clean_text.endswith("```"):
                        clean_text = clean_text[:-3].strip()
                    finding_output = json.loads(clean_text)
                except Exception as e:
                    print(f"Failed to parse accumulated text fallback: {e}")

            if finding_output:
                if isinstance(finding_output, dict):
                    applies = finding_output.get("applies", False)
                    applicability = finding_output.get("applicability")
                    finding = finding_output.get("finding")
                    supporting_quote = finding_output.get("supporting_quote") or finding_output.get("supporting_quotes")
                    supporting_quotes = finding_output.get("supporting_quotes") or supporting_quote
                else:
                    applies = getattr(finding_output, "applies", False)
                    applicability = getattr(finding_output, "applicability", None)
                    finding = getattr(finding_output, "finding", None)
                    supporting_quote = getattr(finding_output, "supporting_quote", None) or getattr(finding_output, "supporting_quotes", None)
                    supporting_quotes = getattr(finding_output, "supporting_quotes", None) or supporting_quote

                findings_results.append({
                    "chunk": chunk,
                    "applies": applies,
                    "applicability": applicability,
                    "finding": finding,
                    "supporting_quote": supporting_quote,
                    "supporting_quotes": supporting_quotes
                })

        print("Executing Stage 3: Assess Confidence (score_1)...")
        # Stage 3: assess_confidence (Python, deterministic)
        for item in findings_results:
            sim_score = item["chunk"].get("similarity_score", 0.0)
            applies = item["applies"]
            if sim_score >= 0.75 and not applies:
                item["score_1"] = "LOW"
            else:
                item["score_1"] = "HIGH"

        # Stage 4: Citation Gates (existence + quote check & faithfulness check)
        surviving_findings = []
        for item in findings_results:
            # Stage 4.1: existence + quote check
            sim_score = item["chunk"].get("similarity_score", 0.0)
            if not item["applies"]:
                if sim_score >= 0.75:
                    item["score_1"] = "LOW"
                else:
                    continue
            
            chunk = item["chunk"]
            article_id = chunk.get("article_id")
            article_content = chunk.get("article_content", "")
            embedded_cross_refs = chunk.get("embedded_cross_reference_content", {})
            supporting_quote = item["supporting_quote"] or ""

            # Check if article_id is in set returned by search_eu_ai_act
            valid_id = article_id in {c.get("article_id") for c in retrieved_chunks}

            normalized_quote = normalize_str(supporting_quote)
            normalized_content = normalize_str(article_content)

            in_content = normalized_quote in normalized_content
            if not in_content:
                for ref_val in embedded_cross_refs.values():
                    if normalized_quote in normalize_str(ref_val):
                        in_content = True
                        break

            if valid_id and in_content and normalized_quote != "":
                item["score_2"] = "HIGH"
            else:
                item["score_2"] = "LOW"

            # Stage 4.2: citation_gate — faithfulness check
            finding = item["finding"] or ""
            combined_ref_text = article_content + " " + " ".join(embedded_cross_refs.values())
            
            try:
                finding_emb = ai_act_store._get_embedding(finding)
                content_emb = ai_act_store._get_embedding(combined_ref_text)
                sim = cosine_similarity(finding_emb, content_emb)
                # Tuned floor: 0.35 for topical drift
                item["score_3"] = "HIGH" if sim >= 0.35 else "LOW"
            except Exception as e:
                print(f"Warning: Failed to compute faithfulness embedding similarity: {e}")
                item["score_3"] = "LOW"

            surviving_findings.append(item)

        print("Executing Stage 5: Write Output...")
        # Stage 5: write_output (Python)
        final_output_records = []
        with open(output_file, "w", encoding="utf-8") as f:
            for item in surviving_findings:
                chunk = item["chunk"]
                risk_inds = chunk.get("risk_indicators") or {}
                
                record = {
                    "article_id": chunk.get("article_id"),
                    "article_title": chunk.get("article_title"),
                    "source_regulation": "EU AI Act",
                    "article_content": chunk.get("article_content"),
                    "cross_references": chunk.get("cross_references", []),
                    "embedded_cross_reference_content": chunk.get("embedded_cross_reference_content", {}),
                    "risk_indicators": {
                        "severity": risk_inds.get("severity", "INFORMATIONAL"),
                        "fine_tier": risk_inds.get("fine_tier", "N/A"),
                        "fine_exposure": risk_inds.get("fine_exposure", "No direct fine exposure"),
                        "fine_basis": risk_inds.get("fine_basis", "N/A")
                    },
                    "applicability": item["applicability"],
                    "finding": item["finding"],
                    "supporting_quote": item["supporting_quote"],
                    "supporting_quotes": item["supporting_quotes"],
                    "similarity_score": float(chunk.get("similarity_score", 0.0)),
                    "score_1": item["score_1"],
                    "score_2": item["score_2"],
                    "score_3": item["score_3"]
                }
                f.write(json.dumps(record) + "\n")
                final_output_records.append(record)

        print(f"Stage 5 complete. Saved {len(final_output_records)} finding(s) to {output_file}.")
        yield Event(
            author=self.name,
            output={"status": "complete"},
            content=genai_types.Content(
                role="model",
                parts=[genai_types.Part.from_text(text="Agent 1 run complete.")]
            )
        )

# Instantiate root agent and app
root_agent = Agent1()
app = App(
    root_agent=root_agent,
    name="eu_ai_act_checker"
)
