import os
import pandas as pd
from flask import Flask, request, render_template, jsonify, send_from_directory
import joblib
import numpy as np
import json
from pathlib import Path

app = Flask(__name__)

# Load model at startup
MODEL_PATH = Path(__file__).parent / 'models' / 'model.joblib'
try:
    pipeline = joblib.load(MODEL_PATH)
    print(f"Model dimuat dari {MODEL_PATH}")
except Exception as e:
    pipeline = None
    print(f"Gagal memuat model: {e}")

# Load metrics
METRICS_PATH = Path(__file__).parent / 'models' / 'metrics.json'
try:
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    best_threshold = metrics.get('threshold', 0.5)
except Exception as e:
    metrics = {}
    best_threshold = 0.5

# Feature names (urutan sesuai dataset - juga urutan kolom yang DIPAKAI model)
FEATURE_NAMES = [
    'Initial_Capital',
    'Financial_Record_Keeping',
    'Internet_Usage',
    'Business_Plan',
    'Partnership',
    'Parent_Business_Experience',
    'Owner_Gender',
    'Education',
    'Marketing_Effort',
    'Professional_Advice',
    'Age',
    'Industry_Experience',
]

# Urutan kolom yang sebenarnya dipakai oleh pipeline (dari get_feature_names_out)
PIPELINE_COLUMN_ORDER = [
    'Age', 'Industry_Experience', 'Initial_Capital', 'Financial_Record_Keeping',
    'Internet_Usage', 'Business_Plan', 'Marketing_Effort', 'Partnership',
    'Parent_Business_Experience', 'Owner_Gender', 'Professional_Advice', 'Education'
]

DECISION_FEATURES = ['Business_Plan', 'Financial_Record_Keeping', 'Initial_Capital', 'Internet_Usage', 'Partnership']


@app.route('/')
def index():
    return render_template('index.html',
                           title='Verdeo UMKM',
                           metrics=metrics,
                           feature_names=FEATURE_NAMES)


@app.route('/model-assets/<path:filename>')
def model_assets(filename):
    return send_from_directory(MODEL_PATH.parent, filename)


@app.route('/predict', methods=['POST'])
def predict():
    if pipeline is None:
        return jsonify({'error': 'Model belum dimuat'}), 500

    try:
        data = request.get_json(force=True)

        # Build fitur dict sesuai urutan kolom pipeline
        feat_values = []
        for col in PIPELINE_COLUMN_ORDER:
            val = data.get(col)
            try:
                val = int(val)
            except (ValueError, TypeError):
                return jsonify({'error': f'Nilai {col} harus bilangan bulat'}), 400
            
            # Validasi range per fitur
            if col == 'Age':
                if not (18 <= val <= 60):
                    return jsonify({'error': 'Usia harus 18-60'}), 400
            elif col == 'Education':
                if not (1 <= val <= 5):
                    return jsonify({'error': 'Pendidikan 1-5'}), 400
            elif col == 'Industry_Experience':
                if not (0 <= val <= 20):
                    return jsonify({'error': 'Pengalaman 0-20'}), 400
            elif col == 'Marketing_Effort':
                if not (1 <= val <= 7):
                    return jsonify({'error': 'Marketing 1-7'}), 400
            elif col == 'Professional_Advice':
                if not (1 <= val <= 7):
                    return jsonify({'error': 'Profesi 1-7'}), 400
            
            feat_values.append(val)

        # Buat DataFrame dengan kolom sesuai pipeline
        feat_dict = {col: feat_values[i] for i, col in enumerate(PIPELINE_COLUMN_ORDER)}
        feature_df = pd.DataFrame([feat_dict], columns=PIPELINE_COLUMN_ORDER)

        # Prediksi probabilitas
        prob = pipeline.predict_proba(feature_df)[0, 1]

        # Determinasi label berdasarkan threshold
        label = 'Sukses' if prob >= best_threshold else 'Tidak Sukses'

        # Simulasi faktor yang bisa diubah (binary features)
        factors = []
        for feat in DECISION_FEATURES:
            # Dapatkan nilai saat ini dari fitur sesuai urutan pipeline
            col_idx = PIPELINE_COLUMN_ORDER.index(feat)
            current_val = feat_values[col_idx]
            opposite = 1 - current_val
            # Modifikasi fitur untuk simulasi
            mod_feat_values = list(feat_values)
            mod_feat_values[col_idx] = opposite
            mod_feat_dict = {col: mod_feat_values[i] for i, col in enumerate(PIPELINE_COLUMN_ORDER)}
            mod_feature_df = pd.DataFrame([mod_feat_dict], columns=PIPELINE_COLUMN_ORDER)
            prob_modified = pipeline.predict_proba(mod_feature_df)[0, 1]
            delta = prob_modified - prob

            if delta > 0:
                factors.append({
                    'name': feat,
                    'value': f"+{round(delta * 100, 1)}%",
                    'description': f'Mengubah {feat} menambah peluang sukses'
                })
            else:
                factors.append({
                    'name': feat,
                    'value': f"{round(delta * 100, 1)}%",
                    'description': f'Mengubah {feat} menurunkan peluang sukses'
                })

        # Urutkan faktor berdasarkan dampak absolut
        factors.sort(key=lambda x: abs(float(x['value'].replace('%', '').replace('+', ''))), reverse=True)

        return jsonify({
            'label': label,
            'probability': round(prob * 100, 1),
            'threshold': best_threshold,
            'probability_text': f"{round(prob * 100)}%",
            'factors': factors[:3],
        })

    except Exception as e:
        import traceback
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)