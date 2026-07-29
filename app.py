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
# 1. Age, 2. Gender (1=Male, 0=Female), 3. Tenure, 4. Usage Frequency
# 5. Support Calls, 6. Payment Delay, 7. Subscription Type (0=Basic, 1=Standard, 2=Premium)
# 8. Contract Length (0=Monthly, 1=Quarterly, 2=Annual), 9. Total Spend, 10. Last Interaction

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Customer Churn Predictor</title>
    <!-- Font Awesome Icons -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <!-- Google Fonts -->
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <!-- Chart.js for Visualizations -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

    <style>
        :root {
            --bg-primary: #0f172a;
            --bg-card: rgba(30, 41, 59, 0.7);
            --border-color: rgba(255, 255, 255, 0.1);
            --accent-glow: #6366f1;
            --accent-gradient: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --danger: #ef4444;
            --success: #10b981;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Inter', sans-serif;
        }

        body {
            background-color: var(--bg-primary);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 2rem 1rem;
            overflow-x: hidden;
            position: relative;
        }

        /* Animated Background Gradients */
        body::before, body::after {
            content: '';
            position: absolute;
            width: 350px;
            height: 350px;
            border-radius: 50%;
            filter: blur(120px);
            z-index: -1;
            animation: pulse 8s infinite alternate ease-in-out;
        }
        body::before {
            top: 5%;
            left: 10%;
            background: rgba(99, 102, 241, 0.35);
        }
        body::after {
            bottom: 5%;
            right: 10%;
            background: rgba(168, 85, 247, 0.35);
            animation-delay: -4s;
        }

        @keyframes pulse {
            0% { transform: scale(1) translate(0, 0); }
            100% { transform: scale(1.2) translate(30px, -30px); }
        }

        .container {
            width: 100%;
            max-width: 1100px;
            background: var(--bg-card);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--border-color);
            border-radius: 24px;
            padding: 2.5rem;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5);
            animation: fadeIn 0.8s ease-out;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }

        header {
            text-align: center;
            margin-bottom: 2.5rem;
        }

        header h1 {
            font-size: 2.2rem;
            font-weight: 700;
            background: var(--accent-gradient);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }

        header p {
            color: var(--text-muted);
            font-size: 0.95rem;
        }

        .main-layout {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 2.5rem;
        }

        @media (max-width: 900px) {
            .main-layout { grid-template-columns: 1fr; }
        }

        /* Form Styles */
        .form-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 1.2rem;
        }

        .input-group {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }

        .input-group label {
            font-size: 0.85rem;
            font-weight: 500;
            color: var(--text-muted);
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }

        .input-group label i {
            color: #818cf8;
        }

        .input-group input, .input-group select {
            width: 100%;
            padding: 0.75rem 1rem;
            border-radius: 12px;
            border: 1px solid var(--border-color);
            background: rgba(15, 23, 42, 0.6);
            color: var(--text-main);
            font-size: 0.95rem;
            transition: all 0.3s ease;
            outline: none;
        }

        .input-group input:focus, .input-group select:focus {
            border-color: #818cf8;
            box-shadow: 0 0 12px rgba(99, 102, 241, 0.4);
        }

        .submit-btn {
            grid-column: span 2;
            padding: 0.9rem;
            margin-top: 0.8rem;
            border: none;
            border-radius: 12px;
            background: var(--accent-gradient);
            color: white;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 0.5rem;
            box-shadow: 0 10px 20px rgba(99, 102, 241, 0.3);
        }

        .submit-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 15px 25px rgba(99, 102, 241, 0.5);
        }

        /* Result & Visualizations Section */
        .analytics-card {
            background: rgba(15, 23, 42, 0.4);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1.5rem;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            min-height: 380px;
            position: relative;
        }

        .placeholder-text {
            color: var(--text-muted);
            font-size: 0.95rem;
        }

        .result-badge {
            font-size: 1.5rem;
            font-weight: 700;
            padding: 0.6rem 1.8rem;
            border-radius: 30px;
            margin-bottom: 1.5rem;
            animation: bounceIn 0.6s cubic-bezier(0.68, -0.55, 0.265, 1.55);
            display: none;
        }

        @keyframes bounceIn {
            0% { transform: scale(0.3); opacity: 0; }
            50% { transform: scale(1.05); }
            100% { transform: scale(1); opacity: 1; }
        }

        .result-badge.churn {
            background: rgba(239, 68, 68, 0.2);
            color: var(--danger);
            border: 1px solid var(--danger);
        }

        .result-badge.retain {
            background: rgba(16, 185, 129, 0.2);
            color: var(--success);
            border: 1px solid var(--success);
        }

        .chart-container {
            width: 100%;
            max-width: 280px;
            height: 220px;
            position: relative;
            display: none;
        }

        /* Loading Spinner */
        .spinner {
            display: none;
            width: 40px;
            height: 40px;
            border: 4px solid rgba(255,255,255,0.1);
            border-left-color: #818cf8;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }

        @keyframes spin {
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>

    <div class="container">
        <header>
            <h1><i class="fa-solid fa-chart-line"></i> Customer Churn Intelligence</h1>
            <p>AdaBoost Classifier ML Model Deployment</p>
        </header>

        <div class="main-layout">
            <!-- Form Section -->
            <form id="predictionForm">
                <div class="form-grid">
                    <div class="input-group">
                        <label><i class="fa-solid fa-user"></i> Age</label>
                        <input type="number" id="age" value="35" min="18" max="100" required>
                    </div>

                    <div class="input-group">
                        <label><i class="fa-solid fa-venus-mars"></i> Gender</label>
                        <select id="gender">
                            <option value="1">Male</option>
                            <option value="0">Female</option>
                        </select>
                    </div>

                    <div class="input-group">
                        <label><i class="fa-solid fa-calendar"></i> Tenure (Months)</label>
                        <input type="number" id="tenure" value="12" min="0" required>
                    </div>

                    <div class="input-group">
                        <label><i class="fa-solid fa-rotate-right"></i> Usage Frequency</label>
                        <input type="number" id="usage" value="15" min="0" required>
                    </div>

                    <div class="input-group">
                        <label><i class="fa-solid fa-headset"></i> Support Calls</label>
                        <input type="number" id="support" value="2" min="0" required>
                    </div>

                    <div class="input-group">
                        <label><i class="fa-solid fa-clock-rotate-left"></i> Payment Delay (Days)</label>
                        <input type="number" id="delay" value="3" min="0" required>
                    </div>

                    <div class="input-group">
                        <label><i class="fa-solid fa-tags"></i> Subscription Type</label>
                        <select id="subscription">
                            <option value="0">Basic</option>
                            <option value="1" selected>Standard</option>
                            <option value="2">Premium</option>
                        </select>
                    </div>

                    <div class="input-group">
                        <label><i class="fa-solid fa-file-contract"></i> Contract Length</label>
                        <select id="contract">
                            <option value="0">Monthly</option>
                            <option value="1" selected>Quarterly</option>
                            <option value="2">Annual</option>
                        </select>
                    </div>

                    <div class="input-group">
                        <label><i class="fa-solid fa-dollar-sign"></i> Total Spend ($)</label>
                        <input type="number" id="spend" value="500" step="0.01" min="0" required>
                    </div>

                    <div class="input-group">
                        <label><i class="fa-solid fa-handshake"></i> Last Interaction (Days)</label>
                        <input type="number" id="interaction" value="10" min="0" required>
                    </div>

                    <button type="submit" class="submit-btn">
                        <i class="fa-solid fa-wand-magic-sparkles"></i> Predict Risk
                    </button>
                </div>
            </form>

            <!-- Visualization & Analytics Section -->
            <div class="analytics-card">
                <div class="spinner" id="spinner"></div>
                
                <div id="placeholder" class="placeholder-text">
                    <i class="fa-solid fa-gauge-high" style="font-size: 3rem; color: #475569; margin-bottom: 1rem;"></i>
                    <p>Enter user data & hit <b>Predict Risk</b> to get realtime AI insights.</p>
                </div>

                <div id="resultBadge" class="result-badge"></div>

                <div id="chartBox" class="chart-container">
                    <canvas id="probabilityChart"></canvas>
                </div>
            </div>
        </div>
    </div>

    <script>
        let myChart = null;

        document.getElementById('predictionForm').addEventListener('submit', async function(e) {
            e.preventDefault();

            const spinner = document.getElementById('spinner');
            const placeholder = document.getElementById('placeholder');
            const resultBadge = document.getElementById('resultBadge');
            const chartBox = document.getElementById('chartBox');

            // Toggle Loading Animation
            placeholder.style.display = 'none';
            resultBadge.style.display = 'none';
            chartBox.style.display = 'none';
            spinner.style.display = 'block';

            // Collect Form Data
            const formData = [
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
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ features: formData })
                });

                const data = await response.json();
                spinner.style.display = 'none';

                if (data.error) {
                    alert('Error: ' + data.error);
                    placeholder.style.display = 'block';
                    return;
                }

                // Render Badge Result
                resultBadge.style.display = 'inline-block';
                if (data.prediction === 1) {
                    resultBadge.className = 'result-badge churn';
                    resultBadge.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i> High Churn Risk';
                } else {
                    resultBadge.className = 'result-badge retain';
                    resultBadge.innerHTML = '<i class="fa-solid fa-circle-check"></i> Low Churn Risk';
                }

                // Render Animated Probability Gauge Chart
                chartBox.style.display = 'block';
                renderChart(data.probabilities);

            } catch (err) {
                spinner.style.display = 'none';
                placeholder.style.display = 'block';
                alert('An error occurred during prediction.');
            }
        });

        function renderChart(probabilities) {
            const ctx = document.getElementById('probabilityChart').getContext('2d');
            
            if (myChart) {
                myChart.destroy();
            }

            const retainProb = (probabilities[0] * 100).toFixed(1);
            const churnProb = (probabilities[1] * 100).toFixed(1);

            myChart = new Chart(ctx, {
                type: 'doughnut',
                data: {
                    labels: ['Retain Prob (%)', 'Churn Prob (%)'],
                    datasets: [{
                        data: [retainProb, churnProb],
                        backgroundColor: ['#10b981', '#ef4444'],
                        borderWidth: 0,
                        hoverOffset: 6
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    animation: {
                        animateScale: true,
                        animateRotate: true,
                        duration: 1200
                    },
                    plugins: {
                        legend: {
                            position: 'bottom',
                            labels: { color: '#94a3b8', font: { family: 'Inter', size: 12 } }
                        },
                        tooltip: {
                            callbacks: {
                                label: function(context) {
                                    return ` ${context.label}: ${context.raw}%`;
                                }
                            }
                        }
                    },
                    cutout: '70%'
                }
            });
        }
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model fileada_model.pkl not loaded properly.'}), 500

    try:
        data = request.get_json()
        features = data.get('features')
        
        if not features or len(features) != 10:
            return jsonify({'error': 'Invalid features vector length.'}), 400

        input_array = np.array([features])
        
        # Predict Class & Probability
        prediction = int(model.predict(input_array)[0])
        probabilities = model.predict_proba(input_array)[0].tolist()

        return jsonify({
            'prediction': prediction,
            'probabilities': probabilities
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
