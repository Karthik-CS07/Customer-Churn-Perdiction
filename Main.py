import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib


df = pd.read_csv("data/Churn_Modelling.csv")
df.head()

df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1, inplace=True)

df.isnull().sum()

df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

df = pd.get_dummies(df, columns=['Geography'], drop_first=True)

X = df.drop('Exited', axis=1)
y = df['Exited']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lr = LogisticRegression()
lr.fit(X_train, y_train)

rf = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42
)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(rf, "model/churn_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

model = joblib.load("model/churn_model.pkl")
scaler = joblib.load("model/scaler.pkl")

new_customer1 =  pd.DataFrame([[600, 40, 3, 60000, 2, 1, 1, 50000, 1, 0, 1]], columns=X.columns)
new_customer1_scaled = scaler.transform(new_customer1)
prediction1 = rf.predict(new_customer1_scaled)

new_customer2 = pd.DataFrame(
    [[450, 1, 52, 1, 120000, 1, 1, 0, 40000, 1, 0]],
    columns=X.columns
)

new_customer2_scaled = scaler.transform(new_customer2)
prediction2 = model.predict(new_customer2_scaled)
print("Churn Prediction (Customer 1):", prediction1)
print("Churn Prediction (Customer 2):", prediction2)
