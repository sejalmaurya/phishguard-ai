import streamlit as st
import pandas as pd
from model import train, inspect, evaluate
st.set_page_config(page_title="PhishGuard AI", page_icon="🛡️", layout="wide")
st.title("PhishGuard AI")
st.caption("Explainable email risk triage · synthetic training dataset")
@st.cache_resource
def model():
    return train()
threshold = st.sidebar.slider("Flagging threshold",0.1,0.9,0.5,0.05)
message = st.text_area("Paste an email or use this synthetic example","Urgent: verify your account password immediately.",height=180)
if message.strip():
    score,flag,terms = inspect(model(),message,threshold)
    a,b=st.columns(2)
    a.metric("Model risk score",f"{score:.1%}")
    b.metric("Triage decision","Review" if flag else "Lower risk")
    if terms:
        st.subheader("Terms contributing to risk")
        st.bar_chart(pd.DataFrame(terms,columns=["Term","Contribution"]).set_index("Term"))
    else:
        st.info("No positive learned terms found; absence of indicators is not evidence of safety.")
    st.warning("Illustrative model only. Confirm sender and requests independently.")
with st.expander("Holdout evaluation"):
    st.json(evaluate())
