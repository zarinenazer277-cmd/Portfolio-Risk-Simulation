PORTFOLIO RISK SIMULATION — STREAMLIT APP

Files:
- app.py: interactive portfolio risk simulation
- requirements.txt: Python packages required by the app

To run locally on Windows with Anaconda:
1. Open Anaconda Prompt.
2. Change directory to this folder.
3. Run: python -m pip install -r requirements.txt
4. Run: python -m streamlit run app.py
5. Open the local URL shown in the prompt (usually http://localhost:8501).

To publish online:
Upload app.py and requirements.txt to a public GitHub repository, then deploy that
repository using Streamlit Community Cloud.

The app downloads market proxy data from Yahoo Finance when historical data is selected.
