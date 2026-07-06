import os
import sys

# Add parent directories to sys.path to enable local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "compliance_orchestrator")))
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from compliance_orchestrator.app.fast_api_app import app
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn

# Locate web_demo directory
web_demo_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_demo")
os.makedirs(web_demo_dir, exist_ok=True)

# Add route to serve the dashboard interface
@app.get("/demo")
async def get_demo():
    return FileResponse(os.path.join(web_demo_dir, "index.html"))

# Mount the static directory
app.mount("/demo_static", StaticFiles(directory=web_demo_dir), name="demo_static")

if __name__ == "__main__":
    print("\n" + "="*50)
    print("STARTING REGULATORY COMPLIANCE TRIAGE WEB DASHBOARD")
    print("Open your browser and navigate to: http://localhost:8000/demo")
    print("="*50 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
