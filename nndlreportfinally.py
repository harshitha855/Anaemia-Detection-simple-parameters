import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix

# -------------------------------------------------------
# 1. LOAD DATASET
# -------------------------------------------------------
df = pd.read_csv("anaemia_dataset1.csv")

# Features & target
X = df.drop("Anaemia", axis=1)
y = df["Anaemia"]

# -------------------------------------------------------
# 2. TRAIN–TEST SPLIT
# -------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------------------------------
# 3. BUILD NEURAL NETWORK MODEL (WITH EPOCHS)
# -------------------------------------------------------
model = MLPClassifier(
    hidden_layer_sizes=(32, 16),   # 2 hidden layers
    max_iter=300,                  # EPOCHS
    activation='relu',
    learning_rate_init=0.001,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

# -------------------------------------------------------
# 4. MODEL EVALUATION
# -------------------------------------------------------
y_pred = model.predict(X_test)

print("\n========== CLASSIFICATION REPORT ==========\n")
print(classification_report(y_test, y_pred))

print("============== CONFUSION MATRIX ==============\n")
print(confusion_matrix(y_test, y_pred))

print("\nTotal Epochs Completed:", model.n_iter_)

# -------------------------------------------------------
# 5. CUSTOM USER INPUT PREDICTION
# -------------------------------------------------------
print("\n\n========== ANAEMIA PREDICTOR ==========\n")
print("Enter your health values below:\n")

hb = float(input("Hemoglobin (g/dL): "))
rbc = float(input("RBC (million/µL): "))
mcv = float(input("MCV (fL): "))
mch = float(input("MCH (pg): "))
age = int(input("Age: "))

# Arrange user data in model format
user_data = [[hb, rbc, mcv, mch, age]]

# Predict
prediction = model.predict(user_data)[0]

print("\n========== RESULT ==========")
if prediction == 1:
    print("⚠ ANAEMIA DETECTED")
else:
    print("✓ NO ANAEMIA")
