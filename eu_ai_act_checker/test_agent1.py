import asyncio
import json
from app.agent import root_agent
from google.adk.runners import InMemoryRunner
from google.adk.apps import App
from google.genai import types

async def run_test():
    # Construct runner
    app = App(root_agent=root_agent, name="app")
    runner = InMemoryRunner(app=app)
    
    session = await runner.session_service.create_session(
        app_name="app", user_id="test_user"
    )
    
    input_data = {
        "system_description": "We are building an emotion recognition system to analyze employee facial expressions during work hours to detect stress levels.",
        "decision_impact": "Monitors employee stress, might impact performance reviews.",
        "who_is_affected": "Employees in our EU office.",
        "data_types": "Biometric data, facial video feeds.",
        "deployment_region": "EU",
        "human_review_present": "No human review, fully automated dashboard."
    }
    
    print("Starting Agent 1 Test Invocations...")
    
    # We pass the input as user message
    new_msg = types.Content(
        role="user",
        parts=[types.Part.from_text(text=json.dumps(input_data))]
    )
    
    async for event in runner.run_async(
        user_id="test_user",
        session_id=session.id,
        new_message=new_msg
    ):
        if event.content:
            text = "".join(p.text for p in event.content.parts if p.text)
            if text:
                print(f"[Event Content] {text}")
        if event.output:
            print(f"[Event Output] {json.dumps(event.output, indent=2)}")

if __name__ == "__main__":
    asyncio.run(run_test())
