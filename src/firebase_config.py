
import json
import streamlit as st
import firebase_admin

from firebase_admin import credentials, firestore


@st.cache_resource
def get_firestore_client():

    try:
        service_account_info = json.loads(
            st.secrets["FIREBASE_SERVICE_ACCOUNT"]
        )

        try:
            firebase_admin.get_app()
        except ValueError:
            credential = credentials.Certificate(
                service_account_info
            )

            firebase_admin.initialize_app(credential)

        return firestore.client()

    except Exception as e:
        raise RuntimeError(
            "Firebase connection failed. Check your Firebase credentials."
        ) from e


def save_document_metadata(
    filename,
    file_type,
    file_size,
    page_count,
    file_hash
):
    db = get_firestore_client()

    document_data = {
        "document_name": filename,
        "file_type": file_type,
        "file_size": file_size,
        "page_count": page_count,
        "file_hash": file_hash,
        "uploaded_at": firestore.SERVER_TIMESTAMP
    }

    doc_ref = db.collection("documents").add(
        document_data
    )

    return doc_ref[1].id


def save_chat_history(
    question,
    answer,
    document_name,
    document_id=None
):
    db = get_firestore_client()

    chat_data = {
        "question": question,
        "answer": answer,
        "document_name": document_name,
        "document_id": document_id,
        "created_at": firestore.SERVER_TIMESTAMP
    }

    db.collection("chat_history").add(chat_data)

    return True
