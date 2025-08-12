

import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

# Load data
DB = pd.read_csv('/content/diabetes.csv')
DB.info()

# Display the first few rows
DB.head()

# Features and target
features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
X = DB[features]
y = DB['Outcome']

# Split into train and test sets (70% test, 30% train)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.7, random_state=42)

# Initialize the Decision Tree classifier
DT = DecisionTreeClassifier()

# Train the model
DT = DT.fit(X_train, y_train)

# Predict on the test set
y_pred = DT.predict(X_test)

# Calculate accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=DT.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=DT.classes_)
disp.plot()

# Classification report
print("Classification Report:\n", classification_report(y_test, y_pred))

# Convert the model to ONNX format
initial_type = [('input', FloatTensorType([None, 8]))]

onx_model = convert_sklearn(DT, initial_types=initial_type)

# Save the model to a file
with open("diabetes_model.onnx", "wb") as f:
    f.write(onx_model.SerializeToString())

pip install skl2onnx

!pip install skl2onnx onnxruntime

import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

# Load data
DB = pd.read_csv('/content/diabetes.csv')
DB.info()

# Display the first few rows
DB.head()

# Features and target
features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
X = DB[features]
y = DB['Outcome']

# Split into train and test sets (70% test, 30% train)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.7, random_state=42)

# Initialize the Decision Tree classifier
DT = DecisionTreeClassifier()

# Train the model
DT = DT.fit(X_train, y_train)

# Predict on the test set
y_pred = DT.predict(X_test)

# Calculate accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=DT.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=DT.classes_)
disp.plot()

# Classification report
print("Classification Report:\n", classification_report(y_test, y_pred))

# Convert the model to ONNX format
initial_type = [('input', FloatTensorType([None, 8]))]

onx_model = convert_sklearn(DT, initial_types=initial_type)

# Save the model to a file
with open("diabetes_model.onnx", "wb") as f:
    f.write(onx_model.SerializeToString())

