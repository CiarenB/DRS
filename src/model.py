import xgboost as xgb
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.calibration import calibration_curve
from sklearn.impute import KNNImputer

df = pd.read_csv('f1_data.csv')
encoded = pd.get_dummies(df, columns=['track', 'tire_compound'])

cols = encoded.columns

encoded['lap_time'] = pd.to_timedelta(encoded['lap_time']).dt.total_seconds()

imputer = KNNImputer(n_neighbors=2)
imputed_data = imputer.fit_transform(encoded)

df = pd.DataFrame(imputed_data, columns=cols).drop(columns=['Unnamed: 0'])



X = df.drop(columns=['label'])
y = df['label']

split_row = 7734

X_train = X.iloc[:split_row]
y_train = y.iloc[:split_row]

X_test = X.iloc[split_row:]
y_test = y.iloc[split_row:]

# Initialize the Regressor
model = xgb.XGBClassifier(
    objective='binary:logistic',
    n_estimators=190, # Started at 100, 190
    learning_rate=0.4, # Started at 0.1, 0.4
    max_depth=1, # Started at 5, 1
    eval_metric='logloss'
)

# Train the model
calibrated_model = CalibratedClassifierCV(estimator=model, method='isotonic', cv=3)
calibrated_model.fit(X_train, y_train)

# Predict percentages
predictions = calibrated_model.predict_proba(X_test)[:, 1]

prob_true, prob_pred = calibration_curve(y_test, predictions, n_bins=10)

print(prob_true, prob_pred)

joblib.dump(calibrated_model, 'model.joblib')

plt.plot([0, 1], [0, 1], linestyle='--', label='Perfect Calibration')
plt.plot(prob_pred, prob_true, marker='.', label='Your XGBoost Model')
plt.xlabel('Predicted Win Probability')
plt.ylabel('Actual Win Rate')
plt.legend()
plt.show()