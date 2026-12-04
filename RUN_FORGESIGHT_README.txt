FORGESIGHT - WINDOWS STARTUP
============================

1. Extract the complete ForgeSight folder.
2. Keep the folder structure unchanged.
3. Install Python 3.12 (64-bit) and ensure the Python Launcher (py) is available.
4. Double-click RUN_FORGESIGHT.bat from inside the extracted ForgeSight folder.
5. Wait for dependency installation, then open http://localhost:8501 if it does not open automatically.

The launcher creates .venv in the project root and invokes its Python directly.
PowerShell script activation is not required.

Important:
- Keep the terminal window open while using ForgeSight.
- To stop the server, press Ctrl+C in that terminal.
- If you previously ran Streamlit, close old Streamlit terminal windows before starting this launcher.
- The dashboard UI dependencies are installed from frontend/requirements.txt.
- Training/inference and AI audit features may require the backend dependencies in the root requirements.txt and a compatible model checkpoint.
- No software setup can guarantee that optional model features work without their required data, model weights, or API credentials.
