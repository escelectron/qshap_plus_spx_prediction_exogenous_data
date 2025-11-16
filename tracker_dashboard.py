'''
Purpose: A 24/7 Flask app to display the latest result.

Action: This is Web App.

What it does: It's a simple Flask app. When a user visits your URL, the app reads the daily_prediction_log.csv file.

It grabs the last line (the latest prediction). It passes this data to an HTML template that displays:

"Prediction for Tomorrow: UP (72% Prob)"

A simple bar chart showing the Q-SHAP+ values for that prediction (e.g., "Sunspot: +0.15", "Gold: -0.05").
'''
# tracker_dashboard.py
import os
import pandas as pd
from flask import Flask, render_template_string

# Path to the log file created by 'run_daily_prediction.py'
PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
PREDICTION_LOG_FILE = os.path.join(RESULT_DIR, "daily_tracker_log.csv")

app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Q-SHAP+ SPX Tracker</title>
    <style>
        body { font-family: sans-serif; margin: 2em; background-color: #f4f4f4; }
        .container { max-w: 800px; margin: auto; background: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        h1, h2 { color: #333; }
        .prediction { text-align: center; margin: 20px 0; }
        .prediction h2 { margin: 0; }
        .prob-up { color: #28a745; font-size: 4em; font-weight: bold; }
        .prob-down { color: #dc3545; font-size: 4em; font-weight: bold; }
        .features { margin-top: 30px; }
        table { width: 100%; border-collapse: collapse; }
        th, td { padding: 8px; border: 1px solid #ddd; text-align: left; }
        th { background-color: #f9f9f9; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Q-SHAP+ SPX Daily Tracker</h1>
        <p>Latest prediction based on exogenous data and Quantum SHAP.</p>
        
        {% if error %}
            <h2 style="color: red;">Error: {{ error }}</h2>
        {% else %}
            <div class="prediction">
                <h2>Prediction for: {{ data.Date }}</h2>
                <p>The model predicts the SPX will move:</p>
                {% if data.Prediction_Label == 1 %}
                    <div class="prob-up">UP</div>
                {% else %}
                    <div class="prob-down">DOWN</div>
                {% endif %}
                <p>Confidence (Probability of UP): <strong>{{ "%.2f"|format(data.Prediction_Prob * 100) }}%</strong></p>
            </div>
            
            <div class="features">
                <h2>Feature Importance (Q-SHAP+ for Today)</h2>
                <p>What features are driving today's prediction?</p>
                <table>
                    <tr><th>Feature</th><th>Importance (Attribution)</th></tr>
                    {% for item in importances %}
                    <tr>
                        <td>{{ item.feature }}</td>
                        <td>{{ "%.4f"|format(item.value) }}</td>
                    </tr>
                    {% endfor %}
                </table>
            </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route('/')
def home():
    try:
        df = pd.read_csv(PREDICTION_LOG_FILE)
        if df.empty:
            return render_template_string(HTML_TEMPLATE, error="Prediction log is empty. Run the prediction script.")
            
        # Get the very last prediction
        latest_data = df.iloc[-1]
        
        # Prepare feature importances
        importances = []
        for col in df.columns:
            if col.startswith("QSHAP_"):
                feature_name = col.replace("QSHAP_", "")
                importances.append({"feature": feature_name, "value": latest_data[col]})
        
        # Sort by absolute importance
        importances.sort(key=lambda x: abs(x['value']), reverse=True)

        return render_template_string(HTML_TEMPLATE, data=latest_data, importances=importances)
        
    except FileNotFoundError:
        return render_template_string(HTML_TEMPLATE, error=f"Log file not found at {PREDICTION_LOG_FILE}")
    except Exception as e:
        return render_template_string(HTML_TEMPLATE, error=str(e))

# Note: For PythonAnywhere, you'll point your "Web" tab to this file.
# The 'app' object will be named 'app' (e.g., 'tracker_dashboard.app')