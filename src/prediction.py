import joblib
import pandas as pd
from sklearn.impute import KNNImputer

load = joblib.load('model.joblib')



df = pd.read_csv('f1_data.csv')
encoded = pd.get_dummies(df, columns=['track', 'tire_compound'])

cols = encoded.columns

encoded['lap_time'] = pd.to_timedelta(encoded['lap_time']).dt.total_seconds()

imputer = KNNImputer(n_neighbors=2)
imputed_data = imputer.fit_transform(encoded)

df = pd.DataFrame(imputed_data, columns=cols).drop(columns=['Unnamed: 0'])

df = df.drop(columns=['label'])

pred = load.predict_proba(df.iloc[[5005]])

print(pred[0][1])