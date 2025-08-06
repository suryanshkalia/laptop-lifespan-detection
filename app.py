from flask import Flask, request, jsonify, render_template, redirect, url_for
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, classification_report
import os

app = Flask(__name__)

try:
    if not os.path.exists('laptops.csv'):
        raise FileNotFoundError("laptops.csv not found!")

    df = pd.read_csv('laptops.csv').drop(columns=['index'])

    X = df[['age', 'battery_wear_level', 'avg_cpu_temp', 'storage_health', 'num_system_crashes']]
    y_lifespan = df['remaining_life']
    y_defects = df['defective_part']

    X_train_life, X_test_life, y_train_life, y_test_life = train_test_split(X, y_lifespan, test_size=0.2, random_state=42)
    X_train_def, X_test_def, y_train_def, y_test_def = train_test_split(X, y_defects, test_size=0.2, random_state=42)

    lifespan_model = LinearRegression().fit(X_train_life, y_train_life)
    defects_model = RandomForestClassifier().fit(X_train_def, y_train_def)

    pred_life = lifespan_model.predict(X_test_life)
    print("Lifespan RMSE:", mean_squared_error(y_test_life, pred_life, squared=False))

    pred_def = defects_model.predict(X_test_def)
    print("Defect classification report:\n", classification_report(y_test_def, pred_def))

except Exception as e:
    print(f"Error: {e}")
    lifespan_model = LinearRegression()
    defects_model = RandomForestClassifier()
    df = pd.DataFrame()

@app.route('/')
def login():
    return render_template('login.html')

@app.route('/login', methods=['POST'])
def login_post():
    try:
        print("Form data received:", request.form)
        email = request.form['email']
        password = request.form['password']
        if email == 'admin@example.com' and password == 'admin123':
            return redirect(url_for('admin'))
        elif email == 'user@example.com' and password == 'user123':
            return redirect(url_for('dashboard'))
        else:
            return "Login failed! Use admin@example.com/admin123 or user@example.com/user123"
    except KeyError as e:
        return f"Error: Missing field {e}", 400

@app.route('/register', methods=['POST'])
def register():
    return redirect(url_for('dashboard'))

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/admin')
def admin():
    return render_template('admin.html')

@app.route('/predict', methods=['POST'])
def predict():
    if df.empty:
        return jsonify({'error': 'No trained model available.'}), 400
    data = request.json
    input_data = [[
        float(data['age']),
        float(data['battery_wear_level']),
        float(data['avg_cpu_temp']),
        float(data['storage_health']),
        float(data['num_system_crashes'])
    ]]
    lifespan = lifespan_model.predict(input_data)[0]
    defect = defects_model.predict(input_data)[0]
    return jsonify({'lifespan': float(lifespan), 'defect': str(defect)})

@app.route('/results')
def results():
    lifespan = request.args.get('lifespan')
    defect = request.args.get('defect')
    return render_template('results.html', lifespan=lifespan, defect=defect)

@app.route('/retrain', methods=['POST'])
def retrain():
    global lifespan_model, defects_model, df
    file = request.files['dataset']
    try:
        df = pd.read_csv(file).drop(columns=['index'])
        if df.empty:
            return jsonify({'success': False, 'error': 'Uploaded file is empty!'}), 400

        X = df[['age', 'battery_wear_level', 'avg_cpu_temp', 'storage_health', 'num_system_crashes']]
        y_lifespan = df['remaining_life']
        y_defects = df['defective_part']

        X_train_life, X_test_life, y_train_life, y_test_life = train_test_split(X, y_lifespan, test_size=0.2, random_state=42)
        X_train_def, X_test_def, y_train_def, y_test_def = train_test_split(X, y_defects, test_size=0.2, random_state=42)

        lifespan_model = LinearRegression().fit(X_train_life, y_train_life)
        defects_model = RandomForestClassifier().fit(X_train_def, y_train_def)

        pred_life = lifespan_model.predict(X_test_life)
        lifespan_rmse = mean_squared_error(y_test_life, pred_life, squared=False)

        pred_def = defects_model.predict(X_test_def)
        defect_class_report = classification_report(y_test_def, pred_def)

        return jsonify({'success': True, 'lifespan_rmse': lifespan_rmse, 'defect_class_report': defect_class_report})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/logout')
def logout():
    return redirect(url_for('login'))

model_performance_history = []

@app.route('/model_performance_history')
def model_performance_history_view():
    if not model_performance_history:
        return jsonify({'message': 'No performance history available.'})

    return jsonify(model_performance_history)


if __name__ == '__main__':
    app.run(debug=True)
