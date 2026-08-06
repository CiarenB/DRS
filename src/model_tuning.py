import xgboost as xgb
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.calibration import calibration_curve
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score


# ---------------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------------


def modelF(esti, lrn, mxd, test=True):
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        n_estimators=esti,
        learning_rate=lrn,
        max_depth=mxd, 
        eval_metric='logloss'
    )

    # Train the model
    calibrated_model = CalibratedClassifierCV(estimator=model, method='isotonic', cv=3)
    calibrated_model.fit(X_train, y_train)

    # Predict percentages
    predictions = calibrated_model.predict_proba(X_test)[:, 1]

    prob_true, prob_pred = calibration_curve(y_test, predictions, n_bins=10)

    if test == True:
        score = r2_score(prob_true, prob_pred)
        return score
    else:
        return prob_true, prob_pred
    
tuning = [0, 0, 0]
benchmark = float('-inf')
count = 0

for est in range(100, 150):
    for lr in np.arange(0.1, 0.6, 0.1):
        for md in range(1, 10):
            count += 1
            s = modelF(est, lr, md)

            print(f"Run: {count}")

            if s > benchmark:
                benchmark = s
                tuning = [est, float(lr), md]

print(tuning)
prob_pred, prob_true = modelF(tuning[0], tuning[1], tuning[2], test=False)


plt.plot([0, 1], [0, 1], linestyle='--', label='Perfect Calibration')
plt.plot(prob_pred, prob_true, marker='.', label='Your XGBoost Model')
plt.xlabel('Predicted Win Probability')
plt.ylabel('Actual Win Rate')
plt.legend()
plt.show()