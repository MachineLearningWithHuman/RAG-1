
import os

import pandas as pd
import requests
import streamlit as st


API_BASE_URL = (
    os.getenv("API_URL") or os.getenv("RAG_API_URL") or "http://api:8000"
).rstrip("/")

st.set_page_config(
    page_title="RAG Quality Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("RAG Quality Dashboard")
st.caption("User feedback and answer-quality monitoring")

# Fetch analytics
@st.cache_data(ttl=30)
def fetch_analytics():
    response = requests.get(
        f"{API_BASE_URL}/feedback/analytics",
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


try:
    data = fetch_analytics()

except requests.RequestException as exc:
    st.error(f"Unable to connect to RAG API: {exc}")
    st.stop()


# KPI metrics
total = data["total_feedback"]
average = data["average_rating"]
positive_rate = data["positive_rate"]
negative_rate = data["negative_rate"]

st.subheader("Quality overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total feedback", total)
col2.metric("Average rating", f"{average:.2f}/5")
col3.metric("Positive rate", f"{positive_rate:.1f}%")
col4.metric("Negative rate", f"{negative_rate:.1f}%")


st.divider()

# Feedback category distribution
st.subheader("Feedback categories")

categories = data.get("categories", [])

if categories:
    category_df = pd.DataFrame(categories)

    st.bar_chart(
        category_df.set_index("category")["count"]
    )
else:
    st.info("No feedback categories available.")


st.divider()

# Recent feedback
st.subheader("Recent user feedback")

feedback = data.get("recent_feedback", [])

if feedback:
    feedback_df = pd.DataFrame(feedback)

    display_columns = [
        "id",
        "question",
        "rating",
        "category",
        "comment",
        "created_at",
    ]

    st.dataframe(
        feedback_df[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    # Low-rated answers
    st.subheader("Answers requiring investigation")

    low_rated = feedback_df[
        feedback_df["rating"] <= 2
    ]

    if not low_rated.empty:
        for _, row in low_rated.iterrows():
            with st.expander(
                f"Rating {row['rating']}/5 — {row['question'][:100]}"
            ):
                st.write("Category:", row["category"])
                st.write("Comment:", row["comment"])
                st.write("Request ID:", row["request_id"])
    else:
        st.success("No low-rated answers found.")

else:
    st.info("No feedback has been submitted yet.")


if st.button("Refresh dashboard"):
    st.cache_data.clear()
    st.rerun()
