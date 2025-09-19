import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

# Title
st.title("📧 Email Spam Detection")
st.write("Analyze emails using Decision Tree and KNN to detect spam.")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("spam.csv", encoding='latin-1')
    df = df[['v1', 'v2']]
    df.columns = ['label', 'text']
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
    return df

df = load_data()

# Sidebar
model_choice = st.sidebar.selectbox("Choose Classifier", ("Decision Tree", "K-Nearest Neighbors"))

# Show dataset
if st.checkbox("Show raw dataset"):
    st.write(df.head())

# Vectorization
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['text'])
y = df['label_num']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
if model_choice == "Decision Tree":
    model = DecisionTreeClassifier(random_state=42)
elif model_choice == "K-Nearest Neighbors":
    model = KNeighborsClassifier(n_neighbors=5)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Results
st.subheader("📊 Model Evaluation")
st.write(f"**Accuracy:** {accuracy_score(y_test, y_pred):.4f}")
st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))

# Test input
st.subheader("✉️ Try it yourself!")
user_input = st.text_area("Enter an email message:")
if user_input:
    input_vec = vectorizer.transform([user_input])
    prediction = model.predict(input_vec)[0]
    label = "Spam" if prediction == 1 else "Not Spam"
    st.write(f"### 🚨 This email is: **{label}**")

