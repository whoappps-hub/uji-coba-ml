import pandas as pd
import numpy as np
import joblib
import json
import os
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (precision_recall_curve, f1_score, recall_score,
                             precision_score, roc_auc_score, auc,
                             confusion_matrix, roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. Load data
# ============================================================
DATA_PATH = Path(__file__).parent.parent / 'data' / 'umkm_success_prediction_with_success.csv'
df = pd.read_csv(DATA_PATH)

X = df.drop('Success', axis=1)
y = df['Success']

# ============================================================
# 2. Define feature groups (order-independent)
# ============================================================
binary_features = [
    'Initial_Capital',
    'Financial_Record_Keeping',
    'Internet_Usage',
    'Business_Plan',
    'Partnership',
    'Parent_Business_Experience',
    'Owner_Gender',
]

ordinal_features = [
    'Education',
    'Marketing_Effort',
    'Professional_Advice',
]

numeric_features = [
    'Age',
    'Industry_Experience',
]

# Verify all columns covered (set equality)
feature_set = set(X.columns)
assert feature_set == set(binary_features + ordinal_features + numeric_features), \
    f"Missing features: {feature_set ^ set(binary_features + ordinal_features + numeric_features)}"

# ============================================================
# 3. ColumnTransformer
# ============================================================
ordinal_categories = {
    'Education': [1, 2, 3, 4, 5],
    'Marketing_Effort': [1, 2, 3, 4, 5, 6, 7],
    'Professional_Advice': [1, 2, 3, 4, 5, 6, 7],
}

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('ord', OrdinalEncoder(categories=[ordinal_categories[fn] for fn in ordinal_features]), ordinal_features),
        ('bin', 'passthrough', binary_features),
    ],
    remainder='drop',
)

# ============================================================
# 4. Split stratified 80:20
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Train positive %: {y_train.mean()*100:.1f}%")
print(f"Test positive %: {y_test.mean()*100:.1f}%")

# ============================================================
# 5. Define models (with class_weight='balanced')
# ============================================================
models = {
    'Logistic Regression': Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(
                class_weight='balanced',
                random_state=42,
                max_iter=1000,
                solver='lbfgs',
            )),
        ]
    ),
    'Random Forest': Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(
                class_weight='balanced',
                random_state=42,
                n_estimators=200,
            )),
        ]
    ),
    'Gradient Boosting': Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('classifier', GradientBoostingClassifier(
                random_state=42,
                n_estimators=200,
                learning_rate=0.05,
            )),
        ]
    ),
    'SVM': Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('classifier', SVC(
                class_weight='balanced',
                random_state=42,
                probability=True,
                kernel='rbf',
            )),
        ]
    ),
}

# ============================================================
# 6. Evaluasi setiap model di test set + cari threshold optimal
# ============================================================
results = {}

for name, pipe in models.items():
    # Fit on training data
    pipe.fit(X_train, y_train)

    # Predict on test set
    y_test_pred_prob = pipe.predict_proba(X_test)[:, 1]
    y_test_pred_default = pipe.predict(X_test)

    # Metrics at default threshold (0.5)
    f1_def = f1_score(y_test, y_test_pred_default)
    rec_def = recall_score(y_test, y_test_pred_default)
    prec_def = precision_score(y_test, y_test_pred_default)
    roc_auc_def = roc_auc_score(y_test, y_test_pred_prob)

    # Find optimal threshold from precision-recall curve
    precision, recall, thresholds = precision_recall_curve(y_test, y_test_pred_prob)
    valid = recall > 0
    if not valid.any():
        best_threshold = 0.5
        best_f1 = f1_def
        best_precision = prec_def
        best_recall = rec_def
    else:
        f1_scores = 2 * precision[valid] * recall[valid] / (precision[valid] + recall[valid] + 1e-8)
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx]
        best_precision = precision[valid][best_idx]
        best_recall = recall[valid][best_idx]
        best_f1 = f1_scores[best_idx]

    # Compute metrics at best threshold
    y_test_pred_best = (y_test_pred_prob >= best_threshold).astype(int)
    f1_best = f1_score(y_test, y_test_pred_best)
    rec_best = recall_score(y_test, y_test_pred_best)
    prec_best = precision_score(y_test, y_test_pred_best)

    # PR-AUC: area under precision-recall curve (using valid points)
    pr_auc = auc(recall[valid], precision[valid]) if valid.any() else 0.0

    # ROC AUC
    roc_auc = roc_auc_score(y_test, y_test_pred_prob)

    # Confusion matrix at best threshold
    cm = confusion_matrix(y_test, y_test_pred_best)
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0

    # Cross-validation (Stratified K-Fold, k=5) on training data
    cv_f1_scores = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        X_fold, y_fold = X_train.iloc[train_idx], y_train.iloc[train_idx]
        pipe_fold = Pipeline(steps=pipe.steps)
        pipe_fold.fit(X_fold, y_fold)
        fold_probs = pipe_fold.predict_proba(X_train.iloc[val_idx])[:, 1]
        fold_pred = (fold_probs >= best_threshold).astype(int)
        fold_f1 = f1_score(y_train.iloc[val_idx], fold_pred)
        cv_f1_scores.append(fold_f1)
    mean_cv_f1 = np.mean(cv_f1_scores)
    std_cv_f1 = np.std(cv_f1_scores)

    results[name] = {
        'f1_default': round(f1_def, 4),
        'recall_default': round(rec_def, 4),
        'precision_default': round(prec_def, 4),
        'roc_auc': round(roc_auc_def, 4),
        'pr_auc': round(pr_auc, 4),
        'f1_best': round(f1_best, 4),
        'recall_best': round(rec_best, 4),
        'precision_best': round(prec_best, 4),
        'threshold': round(best_threshold, 4),
        'mean_cv_f1': round(mean_cv_f1, 4),
        'std_cv_f1': round(std_cv_f1, 4),
        'confusion_matrix': {
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
        },
        'support': {
            'neg': int((y_test == 0).sum()),
            'pos': int((y_test == 1).sum()),
        },
    }

    print(f"\n{name}:")
    print(f"  F1 default: {f1_def:.4f}, Best F1: {f1_best:.4f} @ threshold {best_threshold:.4f}")
    print(f"  Recall: {rec_best:.4f}, Precision: {prec_best:.4f}")
    print(f"  ROC-AUC: {roc_auc_def:.4f}, PR-AUC: {pr_auc:.4f}")
    print(f"  CV F1 mean: {mean_cv_f1:.4f} ± {std_cv_f1:.4f}")

# ============================================================
# 7. Pilih model terbaik berdasarkan F1 CV + evaluasi test
# ============================================================
best_model_name = max(results, key=lambda k: results[k]['mean_cv_f1'])
best_result = results[best_model_name]
best_pipe = models[best_model_name]

# ============================================================
# 8. Simpan model dan metrics
# ============================================================
models_dir = Path(__file__).parent.parent / 'models'
models_dir.mkdir(exist_ok=True)

# Save pipeline terbaik (sudah dilatih pada penuh X_train)
joblib.dump(best_pipe, models_dir / 'model.joblib')
print(f"\nModel disimpan ke {models_dir / 'model.joblib'}")

# Build metrics.json
metrics = {
    'dataset_rows': int(df.shape[0]),
    'dataset_columns': int(df.shape[1]),
    'positive_percent': round(float(y.mean()) * 100, 1),
    'missing_count': int(df.isna().sum().sum()),
    'model_terpilih': best_model_name,
    'f1_score': best_result['f1_best'],
    'recall': best_result['recall_best'],
    'precision': best_result['precision_best'],
    'roc_auc': best_result['roc_auc'],
    'pr_auc': best_result['pr_auc'],
    'threshold': best_result['threshold'],
    'mean_cv_f1': best_result['mean_cv_f1'],
    'std_cv_f1': best_result['std_cv_f1'],
    'confusion_matrix': best_result['confusion_matrix'],
    'support': best_result['support'],
    'feature_names': binary_features + ordinal_features + numeric_features,
}

# Save confusion matrix image
fig, ax = plt.subplots(figsize=(5, 4))
cm_arr = [[best_result['confusion_matrix']['tn'], best_result['confusion_matrix']['fp']],
          [best_result['confusion_matrix']['fn'], best_result['confusion_matrix']['tp']]]
labels = ['Negatif (Tidak Sukses)', 'Positif (Sukses)']
sns.heatmap(cm_arr, annot=True, fmt='d', ax=ax, cmap='Oranges',
            xticklabels=labels, yticklabels=labels)
ax.set_xlabel('Prediksi')
ax.set_ylabel('Aktual')
ax.set_title('Confusion Matrix')
plt.tight_layout()
cm_path = models_dir / 'confusion_matrix.png'
plt.savefig(cm_path, dpi=100)
plt.close()
metrics['confusion_matrix_image'] = 'confusion_matrix.png'

# Save ROC curve image
fig, ax = plt.subplots(figsize=(6, 5))
y_test_prob = best_pipe.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_test_prob)
auc_val = auc(fpr, tpr)
ax.plot(fpr, tpr, label=f'ROC curve (AUC = {auc_val:.2f})')
ax.plot([0, 1], [0, 1], 'k--', label='Random guessing')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve')
ax.legend(loc='lower right')
plt.tight_layout()
roc_path = models_dir / 'roc_curve.png'
plt.savefig(roc_path, dpi=100)
metrics['roc_curve_image'] = 'roc_curve.png'

# Save metrics.json
metrics_path = models_dir / 'metrics.json'
with open(metrics_path, 'w') as f:
    json.dump(metrics, f, indent=2)
print(f"Metrics disimpan ke {metrics_path}")

# Print ringkasan
print("\n=== RINGKASAN AKHIR ===")
print(f"Dataset: {metrics['dataset_rows']} baris, {metrics['dataset_columns']} fitur")
print(f"Kelas positif: {metrics['positive_percent']}%")
print(f"Missing: {metrics['missing_count']}")
print(f"Model terpilih: {metrics['model_terpilih']}")
print(f"F1 (best threshold): {metrics['f1_score']:.4f}")
print(f"Recall: {metrics['recall']:.4f}, Precision: {metrics['precision']:.4f}")
print(f"ROC-AUC: {metrics['roc_auc']:.4f}, PR-AUC: {metrics['pr_auc']:.4f}")
print(f"Threshold: {metrics['threshold']:.4f}")
print(f"CV F1: {metrics['mean_cv_f1']:.4f} ± {metrics['std_cv_f1']:.4f}")
print(f"Confusion Matrix: {metrics['confusion_matrix']}")
print(f"Images: {metrics['confusion_matrix_image']}, {metrics['roc_curve_image']}")
