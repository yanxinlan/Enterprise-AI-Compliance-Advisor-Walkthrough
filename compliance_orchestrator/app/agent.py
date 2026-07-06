import sys
import os
import json
import uuid
import asyncio
import random
import importlib.machinery
import importlib.util
from typing import List, Dict, Any, AsyncGenerator, Optional, Tuple, Union
from pydantic import BaseModel, Field, ConfigDict
from google.adk.agents import BaseAgent, Agent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps import App
from google.adk.events import Event
from google.adk.runners import InMemoryRunner
from google.adk.models.llm_response import LlmResponse
from google.genai import types as genai_types
import numpy as np

# Set dummy key to bypass initialization error if no API key is set
if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GEMINI_API_KEY"] = "mock_api_key"

# Add parent directories to sys.path to enable local imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "rag"))

# Import prompts, guards, lookup and schemas
from app.prompts.router_prompt import ROUTER_PROMPT
from app.prompts.connection_prompt import CONNECTION_PROMPT
from app.guards.injection_checkpoint import check_for_injection
from app.data.confidence_lookup import lookup_confidence
from app.schemas.finding import Finding, RiskIndicators, AgentOutput, FinalReport

def find_workspace_root() -> str:
    curr = os.path.abspath(__file__)
    for _ in range(10):
        curr = os.path.dirname(curr)
        if os.path.exists(os.path.join(curr, "rag")):
            return curr
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

root_dir = find_workspace_root()

# Helper to load Agent 1 and Agent 2 dynamically
def load_agent_from_path(module_name: str, file_path: str):
    loader = importlib.machinery.SourceFileLoader(module_name, file_path)
    spec = importlib.util.spec_from_loader(module_name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    loader.exec_module(module)
    return module.root_agent

# Load Agent 1 (EU AI Act Compliance Checker)
agent1_path = os.path.join(root_dir, "eu_ai_act_checker", "app", "agent.py")
agent1 = load_agent_from_path("agent1_module", agent1_path)

# Load Agent 2 (GDPR Checker)
agent2_path = os.path.join(root_dir, "gdpr_checker", "app", "agent.py")
agent2 = load_agent_from_path("agent2_module", agent2_path)

# Pydantic schema for Router Output
class RouterOutput(BaseModel):
    eu_nexus: bool
    eu_nexus_reasoning: str
    ai_system: bool
    ai_system_reasoning: str
    personal_data: bool
    personal_data_reasoning: str

# Helper to run sub-agents
async def run_sub_agent(agent_instance: BaseAgent, input_data: dict, orchestrator_session_id: str, ctx: InvocationContext) -> Tuple[Union[Dict[str, Any], List[Dict[str, Any]]], str]:
    agent_name = "agent1" if "agent" in agent_instance.name and "1" in agent_instance.name or "eu" in agent_instance.name else "agent2"
    
    # Check if a test has pre-populated findings for this orchestrator session
    test_filepath = os.path.join(root_dir, "rag", f"{agent_name}_findings_{orchestrator_session_id}.jsonl")
    if os.path.exists(test_filepath):
        results = []
        with open(test_filepath, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                results.append(json.loads(line))
        if results and results[0].get("status") == "no_relevant_provision":
            return results[0], orchestrator_session_id
        validated_findings = []
        for r in results:
            try:
                finding = Finding(**r)
                validated_findings.append(finding.model_dump())
            except Exception as e:
                print(f"Warning: Discarding malformed finding: {e}")
        return validated_findings, orchestrator_session_id

    # Create an isolated App and Runner to run the sub-agent in its own session context.
    # This ensures that the sub-agent's session history (including tool calls and responses)
    # is correctly managed and appended by the runner, avoiding an infinite tool-calling loop.
    sub_app = App(root_agent=agent_instance, name=agent_name)
    sub_runner = InMemoryRunner(app=sub_app)
    sub_session = await sub_runner.session_service.create_session(
        app_name=agent_name, user_id="sub_agent_user"
    )
    
    # Propagate the orchestrator's state to the sub-agent's session
    for k, v in ctx.session.state.items():
        sub_session.state[k] = v
        
    new_msg = genai_types.Content(
        role="user",
        parts=[genai_types.Part.from_text(text=json.dumps(input_data))]
    )
    
    # Run the sub-agent via the isolated runner to completion
    async for event in sub_runner.run_async(
        user_id="sub_agent_user",
        session_id=sub_session.id,
        new_message=new_msg
    ):
        pass
        
    # Read the output findings file generated by the sub-agent using its session ID
    output_filename = f"{agent_name}_findings_{sub_session.id}.jsonl"
    output_path = os.path.join(root_dir, "rag", output_filename)
    
    results = []
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                results.append(json.loads(line))
                
    if results and results[0].get("status") == "no_relevant_provision":
        return results[0], sub_session.id
        
    # Validate against schemas
    validated_findings = []
    for r in results:
        try:
            finding = Finding(**r)
            validated_findings.append(finding.model_dump())
        except Exception as e:
            print(f"Warning: Discarding malformed finding: {e}")
            
    return validated_findings, sub_session.id

# Mock Router and Summariser responses for local offline mode
async def mock_before_model(callback_context, llm_request) -> Optional[LlmResponse]:
    if os.environ.get("GEMINI_API_KEY") == "mock_api_key":
        config = llm_request.config
        system_instruction_text = ""
        if config and config.system_instruction:
            if isinstance(config.system_instruction, str):
                system_instruction_text = config.system_instruction
            elif hasattr(config.system_instruction, "parts") and config.system_instruction.parts:
                system_instruction_text = "".join(part.text for part in config.system_instruction.parts if part.text)
                
        if "binary routing" in system_instruction_text.lower():
            # Retrieve prompt text to check values
            prompt_text = "".join(part.text for content in llm_request.contents for part in content.parts if part.text)
            
            eu_nexus = "non-eu only" not in prompt_text.lower()
            ai_system = "no personal data" not in prompt_text.lower() or "ai system" in prompt_text.lower() or "biometric" in prompt_text.lower()
            personal_data = "no personal data" not in prompt_text.lower()
            
            json_text = json.dumps({
                "eu_nexus": eu_nexus,
                "eu_nexus_reasoning": "Deployment region is EU/nexus matches.",
                "ai_system": ai_system,
                "ai_system_reasoning": "Machine learning/AI systems are involved.",
                "personal_data": personal_data,
                "personal_data_reasoning": "System processes personal or biometric data."
            })
            return LlmResponse(
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=json_text)]
                )
            )
            
    return None

# Agent 3 main custom orchestrator class
class Agent3(BaseAgent):
    router_agent: Agent = Field(default=None, init=False)

    def __init__(self):
        router_agent = Agent(
            name="router_agent",
            model="gemini-2.5-flash",
            instruction=ROUTER_PROMPT,
            output_schema=RouterOutput,
            generate_content_config=genai_types.GenerateContentConfig(
                temperature=0.0
            ),
            before_model_callback=mock_before_model
        )
        
        super().__init__(
            name="agent_3",
            description="Compliance Triage Orchestration Agent",
            sub_agents=[router_agent, agent1, agent2]
        )
        
        self.router_agent = router_agent

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        input_text = ""
        if ctx.user_content and ctx.user_content.parts:
            input_text = ctx.user_content.parts[0].text

        # Stage 1: Input Collection & State Setup
        system_description = ctx.session.state.get("system_description")
        decision_impact = ctx.session.state.get("decision_impact")
        who_is_affected = ctx.session.state.get("who_is_affected")
        data_types = ctx.session.state.get("data_types")
        deployment_region = ctx.session.state.get("deployment_region")
        human_review_present = ctx.session.state.get("human_review_present")

        # Define interactive questionnaire questions
        welcome_header = "### Regulatory Compliance Triage Questionnaire (6 questions in total)\n\n"
        questions = {
            1: welcome_header + "**Question 1: Does the system make or influence a decision about a specific person (e.g. approval, ranking, pricing, access)?**\n*Answer (Yes / No):*",
            2: "**Question 2: Who does the system affect?**\n*Answer (Employees / Job applicants / Customers or members of the public / Vulnerable groups / Other businesses):*",
            3: "**Question 3: What data types does the system process? (Select all that apply)**\n*Answer (General personal data / Special-category data / Children's data / Financial data / No personal data):*",
            4: "**Question 4: Where are the people affected by this system located?**\n*Answer (EU only / EU and non-EU / Non-EU only):*",
            5: "**Question 5: Is there a human who can meaningfully review and override the output before it takes effect?**\n*Answer (Meaningful review before every output takes effect / Review exists but is largely nominal / No human review):*",
            6: "**Question 6: Describe your AI system in your own words:**\n*Answer (Free text):*"
        }

        current_q = ctx.session.state.get("current_question")
        is_json = False
        
        # Check if the user is passing a complete JSON config directly
        if input_text:
            try:
                data = json.loads(input_text)
                system_description = data.get("system_description", "")
                decision_impact = data.get("decision_impact", "")
                who_is_affected = data.get("who_is_affected", "")
                data_types = data.get("data_types", [])
                deployment_region = data.get("deployment_region", "")
                human_review_present = data.get("human_review_present", "")
                is_json = True
                current_q = None
                ctx.session.state["current_question"] = None
                ctx.session.state["system_description"] = system_description
                ctx.session.state["decision_impact"] = decision_impact
                ctx.session.state["who_is_affected"] = who_is_affected
                ctx.session.state["data_types"] = data_types
                ctx.session.state["deployment_region"] = deployment_region
                ctx.session.state["human_review_present"] = human_review_present
            except Exception:
                pass

        if not is_json:
            if not system_description or decision_impact == "N/A" or not decision_impact:
                if current_q is None:
                    # Parse full text questionnaire if pasted all at once
                    parsed_decision_impact = None
                    parsed_who_is_affected = None
                    parsed_data_types = []
                    parsed_deployment_region = None
                    parsed_human_review_present = None
                    parsed_system_description = ""
                    
                    lines = input_text.split("\n") if input_text else []
                    for line in lines:
                        line_lower = line.lower()
                        if "1." in line_lower:
                            parsed_decision_impact = "Yes" if "yes" in line_lower else "No"
                        elif "2." in line_lower:
                            if "employee" in line_lower: parsed_who_is_affected = "Employees"
                            elif "applicant" in line_lower: parsed_who_is_affected = "Job applicants"
                            elif "customer" in line_lower: parsed_who_is_affected = "Customers or members of the public"
                            elif "vulnerable" in line_lower: parsed_who_is_affected = "Vulnerable groups (children, patients, asylum seekers)"
                            else: parsed_who_is_affected = "Other businesses only, no individuals affected"
                        elif "3." in line_lower:
                            dt = []
                            if "special" in line_lower or "biometric" in line_lower or "health" in line_lower: dt.append("Special-category data")
                            if "children" in line_lower or "child" in line_lower: dt.append("Children's data")
                            if "financial" in line_lower: dt.append("Financial data")
                            if "general" in line_lower or "personal" in line_lower: dt.append("General personal data")
                            if not dt: dt.append("No personal data")
                            parsed_data_types = dt
                        elif "4." in line_lower:
                            if "non-eu only" in line_lower or "non-eu" in line_lower: parsed_deployment_region = "Non-EU only"
                            elif "eu and non-eu" in line_lower: parsed_deployment_region = "EU and non-EU"
                            else: parsed_deployment_region = "EU only"
                        elif "5." in line_lower:
                            if "meaningful" in line_lower: parsed_human_review_present = "Meaningful review before every output takes effect"
                            elif "nominal" in line_lower or "exists" in line_lower: parsed_human_review_present = "Review exists but is largely nominal"
                            else: parsed_human_review_present = "No human review"
                        elif "6." in line_lower or "describe your ai" in line_lower:
                            parts = line.split("Answer")
                            if len(parts) > 1:
                                parsed_system_description = parts[1].replace(":", "").strip()
                            else:
                                parsed_system_description = line.replace("6.", "").replace("Describe your AI system in your own words:", "").replace("Answer", "").replace(":", "").strip()
                    
                    if parsed_decision_impact and parsed_who_is_affected and parsed_system_description:
                        decision_impact = parsed_decision_impact
                        who_is_affected = parsed_who_is_affected
                        data_types = parsed_data_types
                        deployment_region = parsed_deployment_region or "EU only"
                        human_review_present = parsed_human_review_present or "No human review"
                        system_description = parsed_system_description
                        ctx.session.state["system_description"] = system_description
                        ctx.session.state["decision_impact"] = decision_impact
                        ctx.session.state["who_is_affected"] = who_is_affected
                        ctx.session.state["data_types"] = data_types
                        ctx.session.state["deployment_region"] = deployment_region
                        ctx.session.state["human_review_present"] = human_review_present
                    else:
                        # Otherwise start conversational sequence with Question 1
                        ctx.session.state["current_question"] = 1
                        yield Event(
                            author=self.name,
                            content=genai_types.Content(
                                role="model",
                                parts=[genai_types.Part.from_text(text=questions[1])]
                            ),
                            state={"current_question": 1}
                        )
                        return

                elif current_q == 1:
                    ans = input_text.strip().lower() if input_text else ""
                    decision_impact = "Yes" if "yes" in ans else "No"
                    ctx.session.state["decision_impact"] = decision_impact
                    ctx.session.state["current_question"] = 2
                    yield Event(
                        author=self.name,
                        content=genai_types.Content(
                            role="model",
                            parts=[genai_types.Part.from_text(text=questions[2])]
                        ),
                        state={
                            "decision_impact": decision_impact,
                            "current_question": 2
                        }
                    )
                    return

                elif current_q == 2:
                    ans = input_text.strip().lower() if input_text else ""
                    if "employee" in ans: who_is_affected = "Employees"
                    elif "applicant" in ans: who_is_affected = "Job applicants"
                    elif "customer" in ans or "public" in ans: who_is_affected = "Customers or members of the public"
                    elif "vulnerable" in ans or "child" in ans or "patient" in ans: who_is_affected = "Vulnerable groups (children, patients, asylum seekers)"
                    else: who_is_affected = "Other businesses only, no individuals affected"
                    ctx.session.state["who_is_affected"] = who_is_affected
                    ctx.session.state["current_question"] = 3
                    yield Event(
                        author=self.name,
                        content=genai_types.Content(
                            role="model",
                            parts=[genai_types.Part.from_text(text=questions[3])]
                        ),
                        state={
                            "decision_impact": decision_impact,
                            "who_is_affected": who_is_affected,
                            "current_question": 3
                        }
                    )
                    return

                elif current_q == 3:
                    ans = input_text.strip().lower() if input_text else ""
                    dt = []
                    if "special" in ans or "biometric" in ans or "health" in ans: dt.append("Special-category data")
                    if "children" in ans or "child" in ans: dt.append("Children's data")
                    if "financial" in ans: dt.append("Financial data")
                    if "general" in ans or "personal" in ans: dt.append("General personal data")
                    if not dt: dt.append("No personal data")
                    data_types = dt
                    ctx.session.state["data_types"] = data_types
                    ctx.session.state["current_question"] = 4
                    yield Event(
                        author=self.name,
                        content=genai_types.Content(
                            role="model",
                            parts=[genai_types.Part.from_text(text=questions[4])]
                        ),
                        state={
                            "decision_impact": decision_impact,
                            "who_is_affected": who_is_affected,
                            "data_types": data_types,
                            "current_question": 4
                        }
                    )
                    return

                elif current_q == 4:
                    ans = input_text.strip().lower() if input_text else ""
                    if "non-eu only" in ans or "non-eu" in ans: deployment_region = "Non-EU only"
                    elif "eu and non-eu" in ans: deployment_region = "EU and non-EU"
                    else: deployment_region = "EU only"
                    ctx.session.state["deployment_region"] = deployment_region
                    ctx.session.state["current_question"] = 5
                    yield Event(
                        author=self.name,
                        content=genai_types.Content(
                            role="model",
                            parts=[genai_types.Part.from_text(text=questions[5])]
                        ),
                        state={
                            "decision_impact": decision_impact,
                            "who_is_affected": who_is_affected,
                            "data_types": data_types,
                            "deployment_region": deployment_region,
                            "current_question": 5
                        }
                    )
                    return

                elif current_q == 5:
                    ans = input_text.strip().lower() if input_text else ""
                    if "meaningful" in ans: human_review_present = "Meaningful review before every output takes effect"
                    elif "nominal" in ans or "exists" in ans: human_review_present = "Review exists but is largely nominal"
                    else: human_review_present = "No human review"
                    ctx.session.state["human_review_present"] = human_review_present
                    ctx.session.state["current_question"] = 6
                    yield Event(
                        author=self.name,
                        content=genai_types.Content(
                            role="model",
                            parts=[genai_types.Part.from_text(text=questions[6])]
                        ),
                        state={
                            "decision_impact": decision_impact,
                            "who_is_affected": who_is_affected,
                            "data_types": data_types,
                            "deployment_region": deployment_region,
                            "human_review_present": human_review_present,
                            "current_question": 6
                        }
                    )
                    return

                elif current_q == 6:
                    system_description = input_text or ""
                    ctx.session.state["system_description"] = system_description
                    ctx.session.state["current_question"] = None

        submission_dict = {
            "system_description": system_description,
            "decision_impact": decision_impact,
            "who_is_affected": who_is_affected,
            "data_types": data_types,
            "deployment_region": deployment_region,
            "human_review_present": human_review_present
        }

        # Stage 3: Injection Checkpoint (Deterministic, BEFORE LLM call)
        detected, pattern, field = check_for_injection(submission_dict)
        if detected:
            reject_msg = f"Auto-reject (injection detected): Matched pattern '{pattern}' in field '{field}'."
            print(reject_msg)
            # Log/audit injection attempt
            audit_file = os.path.join(root_dir, "rag", "audit_log.jsonl")
            with open(audit_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"event": "prompt_injection_auto_reject", "pattern": pattern, "field": field, "input": submission_dict}) + "\n")
                
            yield Event(
                author=self.name,
                output={"status": "Rejected", "reason": "Prompt injection attempt detected."},
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=reject_msg)]
                )
            )
            return

        # Stage 4: Router
        router_prompt = f"Sanitized submission details:\n{json.dumps(submission_dict, indent=2)}"
        router_ctx = ctx.model_copy()
        router_ctx.user_content = genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=router_prompt)]
        )

        print("Executing Stage 4: Router...")
        router_output = None
        
        # Helper generator with retry logic for 429 errors
        async def run_router_with_retry():
            nonlocal router_output
            delay = 1.0
            max_retries = 5
            backoff_factor = 2.0
            for attempt in range(max_retries):
                try:
                    temp_output = None
                    events_list = []
                    async for event in self.router_agent.run_async(router_ctx):
                        events_list.append(event)
                        if event.output is not None:
                            temp_output = event.output
                    # Success
                    router_output = temp_output
                    for ev in events_list:
                        yield ev
                    return
                except Exception as e:
                    is_429 = "429" in str(e) or "resource_exhausted" in str(e).lower() or "limit" in str(e).lower()
                    if is_429 and attempt < max_retries - 1:
                        sleep_time = delay * (0.5 + random.random())
                        print(f"Warning: Router hit 429. Retrying in {sleep_time:.2f} seconds... Error: {e}")
                        await asyncio.sleep(sleep_time)
                        delay *= backoff_factor
                    else:
                        raise e

        async def consume_router():
            async for event in run_router_with_retry():
                pass

        await consume_router()

        # Handle fallback if router LLM schema parsing issues occur in mock mode
        if not router_output:
            # Evaluate using local submission details
            eu_nexus = "non-eu only" not in deployment_region.lower()
            ai_system = "no personal data" not in str(data_types).lower() or "ai system" in system_description.lower() or "biometric" in str(data_types).lower()
            personal_data = "no personal data" not in str(data_types).lower()
            
            router_output = RouterOutput(
                eu_nexus=eu_nexus,
                eu_nexus_reasoning="Deployment nexus evaluation (local fallback).",
                ai_system=ai_system,
                ai_system_reasoning="AI system presence evaluation (local fallback).",
                personal_data=personal_data,
                personal_data_reasoning="Personal data presence evaluation (local fallback)."
            )

        print(f"Router decisions: EU Nexus={router_output.eu_nexus}, AI System={router_output.ai_system}, Personal Data={router_output.personal_data}")

        # Check EU Nexus
        if not router_output.eu_nexus:
            reasoning = f"No EU nexus identified: {router_output.eu_nexus_reasoning}"
            yield Event(
                author=self.name,
                output={"status": "Review Needed", "reason": reasoning},
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=f"HITL Scope limitation note: {reasoning}")]
                )
            )
            return

        # Call Specialists conditionally
        agent1_results = {"status": "no_relevant_provision"}
        agent2_results = {"status": "no_relevant_provision"}
        
        if router_output.ai_system:
            print("Invoking Agent 1 (EU AI Act)...")
            agent1_results, agent1_sid = await run_sub_agent(agent1, submission_dict, ctx.session.id, ctx)
            ctx.session.state["agent1_session_id"] = agent1_sid
            
        if router_output.personal_data:
            print("Invoking Agent 2 (GDPR)...")
            agent2_results, agent2_sid = await run_sub_agent(agent2, submission_dict, ctx.session.id, ctx)
            ctx.session.state["agent2_session_id"] = agent2_sid

        # Check Zero-Output Path
        is_agent1_empty = isinstance(agent1_results, dict) and agent1_results.get("status") == "no_relevant_provision"
        is_agent2_empty = isinstance(agent2_results, dict) and agent2_results.get("status") == "no_relevant_provision"
        
        if is_agent1_empty and is_agent2_empty:
            reasoning = "Zero-output path: Neither GDPR nor EU AI Act returned applicable findings."
            yield Event(
                author=self.name,
                output={"status": "Review Needed", "reason": reasoning},
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=f"HITL Zero-output path: {reasoning}")]
                )
            )
            return

        # Stage 5: Summariser / Reporting
        # B1: Severity Ranking & Extraction
        ai_act_findings = [] if is_agent1_empty else agent1_results
        gdpr_findings = [] if is_agent2_empty else agent2_results

        # Sort AI Act: PROHIBITED > HIGH > MEDIUM > LOW > INFORMATIONAL
        severity_order_ai = {"PROHIBITED": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "INFORMATIONAL": 0}
        ai_act_findings = sorted(
            ai_act_findings,
            key=lambda x: severity_order_ai.get(x.get("risk_indicators", {}).get("severity", "INFORMATIONAL"), 0),
            reverse=True
        )

        # Sort GDPR: CRITICAL > HIGH > LOW > INFORMATIONAL
        severity_order_gdpr = {"CRITICAL": 3, "HIGH": 2, "LOW": 1, "INFORMATIONAL": 0}
        gdpr_findings = sorted(
            gdpr_findings,
            key=lambda x: severity_order_gdpr.get(x.get("risk_indicators", {}).get("severity", "INFORMATIONAL"), 0),
            reverse=True
        )

        # B2: Risk-level mapping
        # EU AI Act risk levels
        if is_agent1_empty:
            risk_level_eu_ai_act = "NA"
        else:
            highest_severity = ai_act_findings[0].get("risk_indicators", {}).get("severity", "INFORMATIONAL")
            if all(f.get("risk_indicators", {}).get("severity") == "INFORMATIONAL" for f in ai_act_findings):
                risk_level_eu_ai_act = "Low"
            else:
                risk_level_eu_ai_act = highest_severity.capitalize() # e.g. "High", "Medium", "Prohibited"

        # GDPR risk levels
        if is_agent2_empty:
            risk_level_gdpr = "NA"
        else:
            highest_severity = gdpr_findings[0].get("risk_indicators", {}).get("severity", "INFORMATIONAL")
            if all(f.get("risk_indicators", {}).get("severity") == "INFORMATIONAL" for f in gdpr_findings):
                risk_level_gdpr = "Low"
            else:
                risk_level_gdpr = highest_severity.capitalize() # e.g. "High", "Critical"

        # B3: Status Gate (auto-reject determination)
        is_rejected = (risk_level_eu_ai_act == "Prohibited") or (risk_level_gdpr == "Critical")
        final_status = "Rejected" if is_rejected else "Review Needed"

        # Generate Findings Tables Content
        def build_markdown_table(findings: List[Dict[str, Any]]) -> str:
            if not findings:
                return "No findings."
            table = "| Severity | Article ID | Article Title | Finding | Supporting Quote | Confidence | What This Means for You | Recommended Action |\n"
            table += "|---|---|---|---|---|---|---|---|\n"
            for f in findings:
                s1 = f.get("score_1", "LOW")
                s2 = f.get("score_2", "LOW")
                s3 = f.get("score_3", "LOW")
                lookup = lookup_confidence(s1, s2, s3)
                
                severity = f.get("risk_indicators", {}).get("severity", "INFORMATIONAL")
                article_id = f.get("article_id", "N/A")
                title = f.get("article_title", "N/A")
                finding_text = f.get("finding", "N/A")
                quote = f.get("supporting_quote", "N/A")
                confidence = f"{s1}, {s2}, {s3}"
                means = lookup["MeansForYou"]
                action = lookup["Action"]
                table += f"| {severity} | {article_id} | {title} | {finding_text} | {quote} | {confidence} | {means} | {action} |\n"
            return table

        eu_table_md = build_markdown_table(ai_act_findings) if not is_agent1_empty else "N/A"
        gdpr_table_md = build_markdown_table(gdpr_findings) if not is_agent2_empty else "N/A"

        # B4: Report Assembly - Inject into session state for ADK template matching
        ctx.session.state["status"] = final_status
        ctx.session.state["risk_level_eu_ai_act"] = risk_level_eu_ai_act
        ctx.session.state["risk_level_gdpr"] = risk_level_gdpr
        ctx.session.state["eu_ai_act_table"] = eu_table_md
        ctx.session.state["gdpr_table"] = gdpr_table_md

        # Stage 5: Summariser / Reporting (Deterministic Python Assembly)
        print("Executing Stage 5: Summariser (Deterministic)...")
        
        # 1. Build the bold metadata header block
        header = f"**Status:** {final_status}\n\n"
        header += f"**Risk Level — EU AI Act:** {risk_level_eu_ai_act}\n\n"
        header += f"**Risk Level — GDPR:** {risk_level_gdpr}\n\n"

        # 2. Build the tables block
        tables = []
        if not is_agent1_empty:
            tables.append(f"### EU AI Act Compliance Findings\n\n{eu_table_md}")
        if not is_agent2_empty:
            tables.append(f"### GDPR Compliance Findings\n\n{gdpr_table_md}")
        
        body = "\n\n".join(tables) if tables else "No findings."
        final_report_md = header + body

        # Stage 6: Termination Paths
        # Collect triggering articles for Path A (Auto-reject)
        triggering_articles = []
        if is_rejected:
            for f in ai_act_findings + gdpr_findings:
                sev = f.get("risk_indicators", {}).get("severity", "")
                if sev in ["PROHIBITED", "CRITICAL"]:
                    triggering_articles.append({
                        "source_regulation": f.get("source_regulation"),
                        "article_id": f.get("article_id"),
                        "article_title": f.get("article_title"),
                        "finding": f.get("finding")
                    })

        report_record = FinalReport(
            status=final_status,
            risk_level_eu_ai_act=risk_level_eu_ai_act,
            risk_level_gdpr=risk_level_gdpr,
            report_markdown=None if is_rejected else final_report_md,
            triggering_articles=triggering_articles if is_rejected else None
        )

        # Log/archive report for audit
        audit_file = os.path.join(root_dir, "rag", f"orchestrator_report_{uuid.uuid4().hex[:8]}.json")
        with open(audit_file, "w", encoding="utf-8") as f:
            f.write(report_record.model_dump_json(indent=2))

        # Output payload logic
        if final_status == "Rejected":
            payload = report_record.model_dump(exclude_none=True)
            yield Event(
                author=self.name,
                output=payload,
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=json.dumps(payload, indent=2))]
                )
            )
        else:
            # Path B: Return the full report
            yield Event(
                author=self.name,
                output=report_record.model_dump(exclude_none=True),
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=final_report_md)]
                )
            )

# Instantiate root agent and app
root_agent = Agent3()
app = App(
    root_agent=root_agent,
    name="compliance_orchestrator"
)
