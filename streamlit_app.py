"""Streamlit demo. Run with: streamlit run streamlit_app.py"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000/predict")

st.title("♻️ Waste Sorting Assistant")
st.write("Upload a photo of an item and get disposal and reuse advice.")

location = st.text_input("City or country (optional)")
uploaded = st.file_uploader("Photo of the item", type=["jpg", "jpeg", "png"])

if uploaded:
    st.image(uploaded, width=300)
    if st.button("Analyse"):
        with st.spinner("Analysing..."):
            resp = requests.post(
                API_URL,
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                data={"location": location} if location else {},
                timeout=60,
            )
        if resp.status_code != 200:
            st.error(resp.json().get("detail", "Something went wrong."))
        else:
            data = resp.json()
            if data["recyclable"]:
                st.success(f"♻️ Recyclable ({data['recyclable_probability']:.0%} sure)")
            else:
                st.warning(f"🗑️ General trash ({1 - data['recyclable_probability']:.0%} sure)")
            st.subheader(f"Material: {data['material'].title()} ({data['confidence']:.0%} confident)")
            if data["advice"] is None:
                st.warning(data["message"])
            else:
                a = data["advice"]
                st.markdown(f"**Which bin:** {a['bin']}")
                if a["preparation"]:
                    st.markdown("**How to prepare it:**")
                    for step in a["preparation"]:
                        st.markdown(f"- {step}")
                st.markdown(f"**Reuse idea:** {a['reuse_tip']}")
                st.caption(a["note"] + ("  (template advice: LLM unavailable)" if a.get("source") == "template" else ""))
            with st.expander("Class probabilities"):
                st.bar_chart(data["probabilities"])
