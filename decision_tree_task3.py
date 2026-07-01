import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib

# Step 1: Ensure output folders exist
os.makedirs("../output/charts", exist_ok=True)
os.makedirs("../output/models", exist_ok=True)

# Step 2: Load dataset (choose bank.csv or bank-full.csv)
data = pd.read_csv("../data/bank.csv", sep=";")   # dataset uses ; as separator
print("Dataset Shape:", data.shape)
print("Columns:", data.columns)

# Step 3: Encode categorical variables
label_encoders = {}
for col in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col].astype(str))
    label_encoders[col] = le

# Step 4: Define features and target
X = data.drop('y', axis=1)   # target column is 'y'
y = data['y']

# Step 5: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Step 6: Build Decision Tree Classifier
clf = DecisionTreeClassifier(max_depth=5, random_state=42)
clf.fit(X_train, y_train)

# Step 7: Predictions
y_pred = clf.predict(X_test)

# Step 8: Evaluation
print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Step 9: Visualization of Decision Tree
plt.figure(figsize=(20,10))
plot_tree(clf, feature_names=X.columns, class_names=['No','Yes'], filled=True)
plt.savefig("../output/charts/decision_tree.png")
plt.show()

# Step 10: Feature Importance
plt.figure(figsize=(10,6))
sns.barplot(x=clf.feature_importances_, y=X.columns)
plt.title("Feature Importance in Decision Tree")
plt.tight_layout()
plt.savefig("../output/charts/feature_importance.png")
plt.show()

# Step 11: Save trained model
joblib.dump(clf, "../output/models/decision_tree_model.pkl")
print("\n✅ Model saved to ../output/models/decision_tree_model.pkl")
