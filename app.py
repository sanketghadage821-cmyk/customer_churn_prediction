import os
import pickle
import numpy as np
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

# Load Model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "ada_model.pkl")
model = None

if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
    except Exception as e:
        print(f"Error loading model: {e}")

# Features expected by AdaBoost Classifier (10 Features):
# 1. Age, 2. Gender (1=Male, 0=Female), 3. Tenure, 4. Usage Frequency,
# 5. Support Calls, 6. Payment Delay, 7. Subscription Type, 8. Contract Length, 
# 9. Total Spend, 10. Last Interaction

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Churn Prediction Dashboard</title>
    <!-- Icons & Fonts -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <!-- Chart.js -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

    <style>
        :root {
            --bg-dark: #030712;
            --card-bg: rgba(17, 24, 39, 0.7);
            --border: rgba(255, 255, 255, 0.08);
            --primary: #6366f1;
            --primary-glow: rgba(99, 102, 241, 0.4);
            --accent: #a855f7;
            --text-main: #f9fafb;
            --text-muted: #9ca3af;
            --danger: #f43f5e;
            --danger-bg: rgba(244, 63, 94, 0.15);
            --success: #10b981;
            --success-bg: rgba(16, 185, 129, 0.15);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        body {
            background-color: var(--bg-dark);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 2rem 1rem;
            position: relative;
            overflow-x: hidden;
        }

        /* Ambient Glowing Background Animation */
        .glow-orb {
            position: absolute;
            border-radius: 50%;
            filter: blur(140px);
            z-index: -1;
            animation: float 10s infinite alternate ease-in-out;
            pointer-events: none;
        }

        .glow-orb-1 {
            width: 450px;
            height: 450px;
            top: -10%;
            left: -10%;
            background: rgba(99, 102, 241, 0.25);
        }

        .glow-orb-2 {
            width: 400px;
            height: 400px;
            bottom: -10%;
            right: -10%;
            background: rgba(168, 85, 247, 0.25);
            animation-delay: -5s;
        }

        @keyframes float {
            0% { transform: translate(0, 0) scale(1); }
            100% { transform: translate(40px, 40px) scale(1.15); }
        }

        /* Dashboard Container */
        .dashboard {
            width: 100%;
            max-width: 1180px;
            background: var(--card-bg);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid var(--border);
            border-radius: 28px;
            padding: 2.5rem;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.7);
            animation: slideUp 0.8s cubic-bezier(0.16, 1, 0.3, 1);
        }

        @keyframes slideUp {
            from { opacity: 0; transform: translateY(30px); }
            to { opacity: 1; transform: translateY(0); }
        }

        header {
            text-align: center;
            margin-bottom: 2.5rem;
        }

        header .badge {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.4rem 1rem;
            background: rgba(99, 102, 241, 0.1);
            border: 1px solid rgba(99, 102, 241, 0.3);
            border-radius: 20px;
            color: #818cf8;
            font-size: 0.8rem;
            font-weight: 600;
            letter-spacing: 0.5px;
            margin-bottom: 0.8rem;
            text-transform: uppercase;
        }

        header h1 {
            font-size: 2.5rem;
            font-weight: 700;
            background: linear-gradient(135deg, #ffffff 0%, #94a3b8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: -0.5px;
        }

        .layout-grid {
            display: grid;
            grid-template-columns: 1.2fr 0.8fr;
            gap: 2.5rem;
        }

        @media (max-width: 960px) {
            .layout-grid { grid-template-columns: 1fr; }
        }

        /* Form Controls */
        .form-section {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 1.25rem;
        }

        .field-group {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }

        .field-group label {
            font-size: 0.825rem;
            font-weight: 600;
            color: var(--text-muted);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .field-group label span.val-display {
            color: #818cf8;
            font-weight: 700;
        }

        .input-control {
            width: 100%;
            padding: 0.75rem 1rem;
            background: rgba(3, 7, 18, 0.6);
            border: 1px solid var(--border);
            border-radius: 12px;
            color: var(--text-main);
            font-size: 0.9rem;
            outline: none;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .input-control:focus {
            border-color: var(--primary);
            box-shadow: 0 0 0 4px var(--primary-glow);
        }

        input[type="range"] {
            accent-color: var(--primary);
            cursor: pointer;
            height: 6px;
        }

        .submit-btn {
            grid-column: span 2;
            padding: 1rem;
            margin-top: 0.5rem;
            background: linear-gradient(135deg, var(--primary) 0%, var(--accent) 100%);
            border: none;
            border-radius: 14px;
            color: white;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 0.6rem;
            box-shadow: 0 10px 25px -5px var(--primary-glow);
            transition: all 0.3s ease;
        }

        .submit-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 15px 30px -5px rgba(168, 85, 247, 0.5);
        }

        .submit-btn:active {
            transform: translateY(0);
        }

        /* Analytics Side Card */
        .analytics-card {
            background: rgba(3, 7, 18, 0.4);
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 2rem;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            position: relative;
            min-height: 420px;
        }

        .empty-state {
            color: var(--text-muted);
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 1rem;
        }

        .empty-state i {
            font-size: 3.5rem;
            color: #374151;
        }

        .result-container {
            width: 100%;
            display: none;
            animation: fadeIn 0.5s ease-out;
        }

        @keyframes fadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }

        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.6rem;
            padding: 0.75rem 1.75rem;
            border-radius: 30px;
            font-size: 1.1rem;
            font-weight: 700;
            margin-bottom: 1.5rem;
        }

        .status-badge.churn {
            background: var(--danger-bg);
            color: var(--danger);
            border: 1px solid var(--danger);
        }

        .status-badge.retain {
            background: var(--success-bg);
            color: var(--success);
            border: 1px solid var(--success);
        }

        .chart-box {
            position: relative;
            width: 100%;
            max-width: 260px;
            height: 240px;
            margin: 0 auto;
        }

        /* Loading Spinner */
        .loader {
            display: none;
            width: 48px;
            height: 48px;
            border: 4px solid rgba(255, 255, 255, 0.1);
            border-left-color: var(--primary);
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }
    </style>
</head>
<body>

    <div class="glow-orb glow-orb-1"></div>
    <div class="glow-orb glow-orb-2"></div>

    <div class="dashboard">
        <header>
            <div class="badge"><i class="fa-solid fa-bolt"></i> ML Powered Analytics</div>
            <h1>Customer Churn Intelligence</h1>
        </header>

        <div class="layout-grid">
            <!-- Form Input Panel -->
            <form id="churnForm">
                <div class="form-section">
                    <div class="field-group">
                        <label>Age <span class="val-display" id="ageVal">35</span></label>
                        <input type="range" class="input-control" id="age" min="18" max="100" value="35" oninput="updateVal('age', 'ageVal')">
                    </div>

                    <div class="field-group">
                        <label>Gender</label>
                        <select class="input-control" id="gender">
                            <option value="1">Male</option>
                            <option value="0">Female</option>
                        </select>
                    </div>

                    <div class="field-group">
                        <label>Tenure (Months) <span class="val-display" id="tenureVal">12</span></label>
                        <input type="range" class="input-control" id="tenure" min="0" max="72" value="12" oninput="updateVal('tenure', 'tenureVal')">
                    </div>

                    <div class="field-group">
                        <label>Usage Frequency <span class="val-display" id="usageVal">15</span></label>
                        <input type="range" class="input-control" id="usage" min="0" max="30" value="15" oninput="updateVal('usage', 'usageVal')">
                    </div>

                    <div class="field-group">
                        <label>Support Calls <span class="val-display" id="supportVal">2</span></label>
                        <input type="range" class="input-control" id="support" min="0" max="10" value="2" oninput="updateVal('support', 'supportVal')">
                    </div>

                    <div class="field-group">
                        <label>Payment Delay (Days) <span class="val-display" id="delayVal">3</span></label>
                        <input type="range" class="input-control" id="delay" min="0" max="30" value="3" oninput="updateVal('delay', 'delayVal')">
                    </div>

                    <div class="field-group">
                        <label>Subscription Type</label>
                        <select class="input-control" id="subscription">
                            <option value="0">Basic</option>
                            <option value="1" selected>Standard</option>
                            <option value="2">Premium</option>
                        </select>
                    </div>

                    <div class="field-group">
                        <label>Contract Length</label>
                        <select class="input-control" id="contract">
                            <option value="0">Monthly</option>
                            <option value="1" selected>Quarterly</option>
                            <option value="2">Annual</option>
                        </select>
                    </div>

                    <div class="field-group">
                        <label>Total Spend ($)</label>
                        <input type="number" class="input-control" id="spend" value="500" step="10" min="0" required>
                    </div>

                    <div class="field-group">
                        <label>Last Interaction (Days)</label>
                        <input type="number" class="input-control" id="interaction" value="10" min="0" required>
                    </div>

                    <button type="submit" class="submit-btn">
                        <i class="fa-solid fa-sparkles"></i> Compute Risk Assessment
                    </button>
                </div>
            </form>

            <!-- Real-time Insights Panel -->
            <div class="analytics-card">
                <div class="loader" id="loader"></div>

                <div class="empty-state" id="emptyState">
                    <i class="fa-solid fa-chart-pie"></i>
                    <p>Adjust parameters and click <b>Compute Risk</b> to run predictions.</p>
                </div>

                <div class="result-container" id="resultContainer">
                    <div id="statusBadge" class="status-badge"></div>
                    <div class="chart-box">
                        <canvas id="gaugeChart"></canvas>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        let gaugeChartInstance = null;

        function updateVal(inputId, displayId) {
            document.getElementById(displayId).innerText = document.getElementById(inputId).value;
        }

        document.getElementById('churnForm').addEventListener('submit', async function(e) {
            e.preventDefault();

            const loader = document.getElementById('loader');
            const emptyState = document.getElementById('emptyState');
            const resultContainer = document.getElementById('resultContainer');
            const statusBadge = document.getElementById('statusBadge');

            emptyState.style.display = 'none';
            resultContainer.style.display = 'none';
            loader.style.display = 'block';

            const payload = [
                parseFloat(document.getElementById('age').value),
                parseInt(document.getElementById('gender').value),
                parseFloat(document.getElementById('tenure').value),
                parseFloat(document.getElementById('usage').value),
                parseFloat(document.getElementById('support').value),
                parseFloat(document.getElementById('delay').value),
                parseInt(document.getElementById('subscription').value),
                parseInt(document.getElementById('contract').value),
                parseFloat(document.getElementById('spend').value),
                parseFloat(document.getElementById('interaction').value)
            ];

            try {
                const res = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ features: payload })
                });

                const data = await res.json();
                loader.style.display = 'none';

                if (data.error) {
                    alert('Server Error: ' + data.error);
                    emptyState.style.display = 'flex';
                    return;
                }

                resultContainer.style.display = 'block';

                if (data.prediction === 1) {
                    statusBadge.className = 'status-badge churn';
                    statusBadge.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i> Churn Risk Detected';
                } else {
                    statusBadge.className = 'status-badge retain';
                    statusBadge.innerHTML = '<i class="fa-solid fa-circle-check"></i> Retention Likely';
                }

                renderChart(data.probabilities);

            } catch (err) {
                loader.style.display = 'none';
                emptyState.style.display = 'flex';
                alert('Connection error occurred.');
            }
        });

        function renderChart(probs) {
            const ctx = document.getElementById('gaugeChart').getContext('2d');
            const retainPct = (probs[0] * 100).toFixed(1);
            const churnPct = (probs[1] * 100).toFixed(1);

            if (gaugeChartInstance) {
                gaugeChartInstance.destroy();
            }

            gaugeChartInstance = new Chart(ctx, {
                type: 'doughnut',
                data: {
                    labels: ['Retain Prob (%)', 'Churn Prob (%)'],
                    datasets: [{
                        data: [retainPct, churnPct],
                        backgroundColor: ['#10b981', '#f43f5e'],
                        borderWidth: 0,
                        hoverOffset: 4
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    animation: {
                        animateScale: true,
                        animateRotate: true,
                        duration: 1000
                    },
                    plugins: {
                        legend: {
                            position: 'bottom',
                            labels: { color: '#9ca3af', font: { family: 'Plus Jakarta Sans', size: 12 } }
                        }
                    },
                    cutout: '75%'
                }
            });
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'ada_model.pkl file not loaded.'}), 500

    try:
        data = request.get_json()
        features = data.get('features')

        if not features or len(features) != 10:
            return jsonify({'error': 'Expected array of 10 features.'}), 400

        input_data = np.array([features])
        prediction = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0].tolist()

        return jsonify({
            'prediction': prediction,
            'probabilities': probabilities
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
