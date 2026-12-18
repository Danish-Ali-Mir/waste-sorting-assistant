"""Streamlit demo. Run with: streamlit run streamlit_app.py"""
import datetime as dt
import hashlib
import os
import re

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000/predict")
CHAT_URL = os.getenv("CHAT_URL", API_URL.rsplit("/", 1)[0] + "/chat")
FINAL_RUN = os.getenv("FINAL_RUN", "none_seed1")  # the run copied to weights/best_model.pt
REAL_WORLD_DIR = os.getenv("REAL_WORLD_DIR", "data/real_world")
FEEDBACK_CSV = "results/feedback.csv"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SUGGESTIONS = ["Why does it go in this bin?", "What if it is dirty?", "How can I reuse it?"]


def call_api(image_name, image_bytes, mime):
    try:
        resp = requests.post(API_URL, files={"file": (image_name, image_bytes, mime)}, timeout=120)
    except requests.exceptions.RequestException as exc:
        st.error(f"Could not reach the API at {API_URL}. Is uvicorn running? ({exc})")
        return None
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", "Something went wrong.")
        except ValueError:
            detail = f"Server error ({resp.status_code})."
        st.error(detail)
        return None
    return resp.json()


def call_chat(material, confidence, history, question):
    payload = {"material": material, "confidence": confidence,
               "history": history[-6:], "question": question}
    try:
        resp = requests.post(CHAT_URL, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()["answer"]
    except requests.exceptions.RequestException as exc:
        return f"Sorry, I could not reach the assistant ({exc})."
    except (ValueError, KeyError):
        return "Sorry, I got an unexpected reply from the assistant."


def save_feedback(image_bytes, image_name, predicted, confidence, true_class):
    """Save the photo under data/real_world/<true_class>/ and log the outcome."""
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    stem, ext = os.path.splitext(image_name)
    ext = ext.lower() if ext.lower() in (".jpg", ".jpeg", ".png") else ".jpg"
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", stem)[:30] or "photo"
    folder = os.path.join(REAL_WORLD_DIR, true_class)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{stem}_{stamp}{ext}")
    with open(path, "wb") as f:
        f.write(image_bytes)

    os.makedirs(os.path.dirname(FEEDBACK_CSV), exist_ok=True)
    row = pd.DataFrame([{"time": stamp, "file": path, "predicted": predicted,
                         "confidence": round(confidence, 3), "true_class": true_class,
                         "correct": predicted == true_class}])
    row.to_csv(FEEDBACK_CSV, mode="a", header=not os.path.exists(FEEDBACK_CSV), index=False)
    return path


def show_result(data):
    if data["recyclable"]:
        st.success(f"♻️ Recyclable ({data['recyclable_probability']:.0%} sure)")
    else:
        st.warning(f"🗑️ General trash ({1 - data['recyclable_probability']:.0%} sure)")
    st.subheader(f"Material: {data['material'].title()} ({data['confidence']:.0%} confident)")

    st.markdown("**Top predictions**")
    top3 = sorted(data["probabilities"].items(), key=lambda kv: kv[1], reverse=True)[:3]
    for name, p in top3:
        st.progress(min(max(p, 0.0), 1.0), text=f"{name.title()}: {p:.0%}")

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


def chat_section(data):
    """Follow-up questions about the analysed item, answered by the LLM."""
    st.divider()
    st.markdown("**Ask about this item**")
    history = st.session_state.setdefault("chat", [])
    box = st.container()  # messages are drawn here, above the buttons and the input box

    clicked = None
    for col, text in zip(st.columns(len(SUGGESTIONS)), SUGGESTIONS):
        if col.button(text, key=f"suggestion_{text}"):
            clicked = text
    typed = st.chat_input("Ask a question, e.g. can I recycle it with the lid on?")

    question = typed or clicked
    if question:
        with st.spinner("Thinking..."):
            answer = call_chat(data["material"], data["confidence"], history, question)
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})

    with box:
        for message in history:
            with st.chat_message(message["role"]):
                st.write(message["content"])


def feedback_section(data):
    st.divider()
    st.markdown("**Was this right?** Your answer saves the photo into your real-world test set.")
    if st.session_state.get("saved"):
        st.success(f"Saved to {st.session_state['saved']}")
        return
    verdict = st.radio("Prediction", ["Yes, correct", "No, it is something else"],
                       horizontal=True, label_visibility="collapsed")
    true_class = data["material"] if verdict.startswith("Yes") else st.selectbox("What is it really?", CLASSES)
    if st.button("Save to real-world test set"):
        st.session_state["saved"] = save_feedback(
            st.session_state["image_bytes"], st.session_state["image_name"],
            data["material"], data["confidence"], true_class)
        st.rerun()


def results_tab():
    st.subheader("Model comparison on the TrashNet test set")
    try:
        summary = pd.read_csv("results/summary_test.csv", header=[0, 1], index_col=0)
        order = [r for r in ["baseline", "none", "weights", "oversample"] if r in summary.index]
        summary = summary.loc[order]
        cols = ["accuracy", "macro_f1", "trash_precision", "trash_recall", "trash_f1", "binary_accuracy"]
        table = summary.xs("mean", axis=1, level=1)[cols].astype(float).round(3)
        st.dataframe(table)
        st.caption("baseline = small CNN from scratch; the others are MobileNetV2 with different imbalance strategies. Mean over 3 seeds. Only 20 trash images are in the test set, so differences of a few "
                   "points are within noise. A model that always answers 'recyclable' scores 0.947 binary accuracy.")
    except Exception:
        st.info("No results found. Run `python evaluate.py --split test` first (needs results/summary_test.csv).")

    matrix = f"results/confusion_test_{FINAL_RUN}.png"
    if os.path.exists(matrix):
        st.subheader(f"Confusion matrix of the final model ({FINAL_RUN})")
        st.image(matrix)

    if os.path.exists(FEEDBACK_CSV):
        fb = pd.read_csv(FEEDBACK_CSV)
        st.subheader("Photos you labelled in this demo")
        st.write(f"{len(fb)} photos saved, {fb['correct'].mean():.0%} predicted correctly.")


def main():
    st.set_page_config(page_title="Waste Sorting Assistant", page_icon="♻️")
    st.title("♻️ Waste Sorting Assistant")
    st.write("Take or upload a photo of an item to find out what it is made of, "
             "whether it is recyclable, and what to do with it. Then ask follow-up questions.")

    tab_classify, tab_results = st.tabs(["Classify an item", "Model results"])

    with tab_classify:
        source = st.radio("Photo source", ["Upload a photo", "Use the camera"], horizontal=True)
        if source == "Upload a photo":
            image_file = st.file_uploader("Photo of the item", type=["jpg", "jpeg", "png"])
        else:
            image_file = st.camera_input("Take a photo of the item")

        if image_file is not None:
            image_bytes = image_file.getvalue()
            image_id = hashlib.md5(image_bytes).hexdigest()
            image_name = getattr(image_file, "name", None) or "camera.jpg"
            if source == "Upload a photo":
                st.image(image_bytes, width=300)

            if st.button("Analyse"):
                with st.spinner("Analysing... the first request can take a minute while the LLM loads"):
                    result = call_api(image_name, image_bytes, getattr(image_file, "type", None) or "image/jpeg")
                if result is not None:
                    st.session_state.update(result=result, image_id=image_id, image_bytes=image_bytes,
                                            image_name=image_name, saved=None, chat=[])

            if st.session_state.get("image_id") == image_id:
                show_result(st.session_state["result"])
                chat_section(st.session_state["result"])
                feedback_section(st.session_state["result"])

    with tab_results:
        results_tab()


if __name__ == "__main__":
    main()
