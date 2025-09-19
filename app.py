import streamlit as st
import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ---------------------------
# Streamlit Config
# ---------------------------
st.set_page_config(page_title="SQL + ML Workflow", page_icon="🗄️", layout="centered")

st.title("🗄️ SQL Database + ML Workflow")
st.write("### Managed structured data and integrated with ML workflows.")

# ---------------------------
# Setup SQLite Database
# ---------------------------
@st.cache_resource
def init_db():
    conn = sqlite3.connect(":memory:")  # in-memory DB
    cur = conn.cursor()
    # Create sample table
    cur.execute("""
        CREATE TABLE employees (
            id INTEGER PRIMARY KEY,
            age INTEGER,
            salary INTEGER,
            department TEXT,
            promoted INTEGER
        )
    """)
    # Insert sample rows
    sample_data = [
        (25, 30000, "HR", 0),
        (30, 40000, "Finance", 1),
        (28, 35000, "IT", 0),
        (40, 70000, "Finance", 1),
        (35, 60000, "IT", 1),
        (29, 32000, "HR", 0),
        (45, 80000, "Management", 1)
    ]
    cur.executemany("INSERT INTO employees(age, salary, department, promoted) VALUES (?,?,?,?)", sample_data)
    conn.commit()
    return conn

conn = init_db()

# ---------------------------
# SQL Query Section
# ---------------------------
st.subheader("📊 Run SQL Query")
query = st.text_area("Enter SQL Query:", "SELECT * FROM employees")

try:
    df = pd.read_sql_query(query, conn)
    st.dataframe(df)
except Exception as e:
    st.error(f"Error: {e}")
    df = None

# ---------------------------
# ML Integration
# ---------------------------
if df is not None and "promoted" in df.columns:
    st.subheader("🤖 ML Workflow on Query Result")
    st.write("Using Logistic Regression to predict promotion status based on Age & Salary.")

    try:
        X = df[["age", "salary"]]
        y = df["promoted"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        model = LogisticRegression()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        st.success(f"Model Accuracy: {acc:.2f}")
        st.write("Predictions vs True Labels:")
        st.write(pd.DataFrame({"True": y_test.values, "Predicted": preds}))
    except Exception as e:
        st.warning(f"ML training skipped: {e}")
else:
    st.info("Run a query that returns `promoted` column to train ML model.")