
# import requests
# import streamlit as st

# API_URL = "http://127.0.0.1:8000"

# st.set_page_config(
#     page_title="Enterprise RAG Assistant",
#     page_icon="🔎",
#     layout="wide",
# )

# st.title("Enterprise RAG Assistant")
# st.caption("LangChain · Qdrant · Ollama · FastAPI")

# # --------------------------------------------------
# # API health
# # --------------------------------------------------

# try:
#     health = requests.get(f"{API_URL}/health", timeout=5)
#     health.raise_for_status()
#     st.sidebar.success("RAG API connected")
# except requests.RequestException:
#     st.sidebar.error("RAG API unavailable")
#     st.sidebar.caption("Start FastAPI on port 8000.")

# top_k = st.sidebar.slider(
#     "Retrieved chunks",
#     min_value=1,
#     max_value=10,
#     value=3,
# )

# if st.sidebar.button("Clear conversation"):
#     st.session_state.messages = []
#     st.rerun()

# # --------------------------------------------------
# # Conversation state
# # --------------------------------------------------

# if "messages" not in st.session_state:
#     st.session_state.messages = []

# # --------------------------------------------------
# # Render conversation history
# # --------------------------------------------------

# for message in st.session_state.messages:
#     with st.chat_message(message["role"]):
#         st.markdown(message["content"])

#         if message["role"] == "assistant":
#             sources = message.get("sources", [])

#             if sources:
#                 with st.expander("Retrieved sources"):
#                     for source in sources:
#                         st.markdown(
#                             f"**{source.get('source_id', 'Source')}**"
#                         )
#                         st.write(
#                             "File:",
#                             source.get("source", "Unknown"),
#                         )
#                         st.write(
#                             "Chunk position:",
#                             source.get("start_index", "Unknown"),
#                         )
#                         # st.write(
#                         #     "Similarity score:",
#                         #     source.get("similarity_score", "Unknown"),
#                         # )
#                         st.write(
#                             "Hybrid RRF score:",
#                             source.get("hybrid_score", "Unknown"),
#                         )

#                         st.write(
#                             "Cross-encoder rerank score:",
#                             source.get("rerank_score", "Unknown"),
#                         )

# # --------------------------------------------------
# # Chat input and API request
# # --------------------------------------------------

# question = st.chat_input("Ask a question about your knowledge base...")

# if question:
#     st.session_state.messages.append({
#         "role": "user",
#         "content": question,
#     })

#     with st.chat_message("user"):
#         st.markdown(question)

#     with st.chat_message("assistant"):
#         with st.spinner("Retrieving context and generating answer..."):
#             try:
#                 response = requests.post(
#                     f"{API_URL}/query",
#                     json={
#                         "question": question,
#                         "top_k": top_k,
#                     },
#                     timeout=180,
#                 )

#                 response.raise_for_status()
#                 result = response.json()

#                 answer = result.get(
#                     "answer",
#                     "No answer returned.",
#                 )
#                 sources = result.get("sources", [])

#                 st.markdown(answer)

#                 if sources:
#                     with st.expander("Retrieved sources"):
#                         for source in sources:
#                             st.markdown(
#                                 f"**{source.get('source_id', 'Source')}**"
#                             )
#                             st.write(
#                                 "File:",
#                                 source.get("source", "Unknown"),
#                             )
#                             st.write(
#                                 "Chunk position:",
#                                 source.get("start_index", "Unknown"),
#                             )
#                             st.write(
#                                 "Similarity score:",
#                                 source.get("similarity_score", "Unknown"),
#                             )

#                 st.session_state.messages.append({
#                     "role": "assistant",
#                     "content": answer,
#                     "sources": sources,
#                 })

#             except requests.RequestException as exc:
#                 error_message = f"API request failed: {exc}"
#                 st.error(error_message)

#                 st.session_state.messages.append({
#                     "role": "assistant",
#                     "content": error_message,
#                     "sources": [],
#                 })







import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Inside Docker Compose, "localhost" is the frontend container itself:
# the API is reached by its service name. Local runs set
# API_URL=http://localhost:8000 in .env.
API_URL = os.getenv("API_URL", "http://api:8000").rstrip("/")
REQUEST_TIMEOUT = 180

st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="🔎",
    layout="wide",
)

st.title("Enterprise RAG Assistant")
st.caption("LangChain · Qdrant · Ollama · FastAPI")

# --------------------------------------------------
# Session state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# Tokens live only in server-side session state (per browser tab),
# never in the URL or in logs. None means "not signed in".
st.session_state.setdefault("auth", None)
st.session_state.setdefault("auth_notice", None)
# Ingestion jobs submitted in this browser session: [{job_id, filename}]
st.session_state.setdefault("submitted_jobs", [])

UPLOAD_ROLES = {"admin", "editor"}
DELETE_ROLES = {"admin", "editor"}

# --------------------------------------------------
# Authenticated API access
# --------------------------------------------------


def _store_tokens(token_data):
    st.session_state.auth["access_token"] = token_data["access_token"]
    st.session_state.auth["refresh_token"] = token_data["refresh_token"]


def _refresh_tokens():
    """Rotate the refresh token; returns False if the session is over."""

    try:
        response = requests.post(
            f"{API_URL}/auth/refresh",
            json={"refresh_token": st.session_state.auth["refresh_token"]},
            timeout=15,
        )
    except requests.RequestException:
        return False

    if response.status_code != 200:
        return False

    _store_tokens(response.json())
    return True


def _end_session(notice):
    st.session_state.auth = None
    st.session_state.messages = []
    st.session_state.submitted_jobs = []
    st.session_state.pop("pending_delete", None)
    st.session_state.auth_notice = notice
    st.rerun()


def api_request(method, path, **kwargs):
    """Call the API with the current access token.

    On 401 the access token has expired or been revoked: rotate the
    refresh token once and retry. If that fails too, the session is
    over and the user is sent back to the sign-in form.
    """

    for attempt in range(2):
        response = requests.request(
            method,
            f"{API_URL}{path}",
            headers={
                "Authorization": (
                    f"Bearer {st.session_state.auth['access_token']}"
                )
            },
            **kwargs,
        )

        if response.status_code != 401:
            return response

        if attempt == 0 and not _refresh_tokens():
            break

    _end_session("Your session has expired. Please sign in again.")


def sign_in(email, password):
    try:
        response = requests.post(
            f"{API_URL}/auth/login",
            json={"email": email, "password": password},
            timeout=15,
        )
    except requests.RequestException as exc:
        st.error(f"Could not reach the API: {exc}")
        return

    if response.status_code == 429:
        st.error("Too many sign-in attempts. Wait a minute and try again.")
        return

    if response.status_code != 200:
        # Same message for unknown email and wrong password.
        st.error("Invalid email or password.")
        return

    st.session_state.auth = {"user": None}
    _store_tokens(response.json())

    me = api_request("GET", "/auth/me", timeout=15)
    me.raise_for_status()
    st.session_state.auth["user"] = me.json()
    st.session_state.auth_notice = None
    st.rerun()


def sign_out():
    try:
        api_request("POST", "/auth/logout", timeout=15)
    except requests.RequestException:
        pass  # Signing out locally still succeeds.
    _end_session(None)

# --------------------------------------------------
# API health
# --------------------------------------------------

def check_api():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5,
        )
        response.raise_for_status()
        return True
    except requests.RequestException:
        return False


api_available = check_api()

# --------------------------------------------------
# Sidebar: system status
# --------------------------------------------------

st.sidebar.header("System status")

if api_available:
    st.sidebar.success("RAG API connected")
else:
    st.sidebar.error("RAG API unavailable")

# --------------------------------------------------
# Sign-in gate
# --------------------------------------------------

if st.session_state.auth is None:

    st.subheader("Sign in")

    if st.session_state.auth_notice:
        st.info(st.session_state.auth_notice)

    with st.form("sign_in", clear_on_submit=True):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button(
            "Sign in",
            disabled=not api_available,
        )

    if submitted:
        if not email or not password:
            st.error("Enter your email and password.")
        else:
            sign_in(email, password)

    st.stop()

current_user = st.session_state.auth["user"]
can_upload = current_user["role"] in UPLOAD_ROLES
can_delete = current_user["role"] in DELETE_ROLES

st.sidebar.write(f"Signed in as **{current_user['email']}**")
st.sidebar.caption(f"Role: {current_user['role']}")

if st.sidebar.button("Sign out"):
    sign_out()

# The API enforces user:manage on /users; hiding the page for other
# roles only avoids showing them controls that would return 403.
is_admin = current_user["role"] == "admin"
view = "Chat"

if is_admin:
    view = st.sidebar.radio(
        "View",
        ["Chat", "User management"],
        key="view",
        horizontal=True,
    )

st.sidebar.divider()

# --------------------------------------------------
# Sidebar: retrieval configuration
# --------------------------------------------------

st.sidebar.header("Retrieval configuration")

top_k = st.sidebar.slider(
    "Final context chunks",
    min_value=1,
    max_value=10,
    value=3,
)

st.sidebar.divider()

# --------------------------------------------------
# Sidebar: document upload
# --------------------------------------------------

st.sidebar.header("Document ingestion")

if not can_upload:
    st.sidebar.caption("Your role can query documents but not upload them.")

uploaded_files = None if not can_upload else st.sidebar.file_uploader(
    "Upload knowledge documents",
    type=["pdf", "docx", "txt", "csv"],
    accept_multiple_files=True,
)

if st.sidebar.button(
    "Upload documents",
    disabled=not api_available or not uploaded_files or not can_upload,
):
    for uploaded_file in uploaded_files:

        with st.sidebar.status(
            f"Uploading {uploaded_file.name}..."
        ) as status:

            try:
                response = api_request(
                    "POST",
                    "/ingest",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type
                            or "application/octet-stream",
                        )
                    },
                    timeout=REQUEST_TIMEOUT,
                )

                response.raise_for_status()
                result = response.json()

                if result.get("job_id"):
                    # 202: stored and queued; the worker indexes it.
                    st.session_state.submitted_jobs.append({
                        "job_id": result["job_id"],
                        "filename": uploaded_file.name,
                    })
                    status.update(
                        label=f"Queued: {uploaded_file.name}",
                        state="complete",
                    )
                else:
                    status.update(
                        label=f"Already indexed: {uploaded_file.name}",
                        state="complete",
                    )

            except requests.RequestException as exc:
                status.update(
                    label=f"Failed: {uploaded_file.name}",
                    state="error",
                )
                st.sidebar.error(str(exc))

    st.rerun()

# --------------------------------------------------
# Sidebar: ingestion job status
# --------------------------------------------------

JOB_LABELS = {
    "queued": "⏳ Waiting for a worker",
    "processing": "⚙️ Processing",
    "retrying": "🔁 Retrying",
    "completed": "✅ Indexed",
    "failed": "❌ Failed",
}

if st.session_state.submitted_jobs:

    st.sidebar.subheader("Ingestion jobs")

    for submitted in reversed(st.session_state.submitted_jobs[-10:]):
        try:
            response = api_request(
                "GET",
                f"/ingestion-jobs/{submitted['job_id']}",
                timeout=15,
            )
        except requests.RequestException:
            st.sidebar.caption(f"{submitted['filename']}: status unavailable")
            continue

        if response.status_code != 200:
            st.sidebar.caption(f"{submitted['filename']}: not found")
            continue

        job = response.json()
        st.sidebar.write(
            f"**{submitted['filename']}**: "
            f"{JOB_LABELS.get(job['status'], job['status'])}"
        )
        if job["status"] in {"failed", "retrying"} and job.get("error_message"):
            st.sidebar.caption(job["error_message"])

    st.sidebar.caption(
        "Indexing runs in the background worker. "
        "Use Refresh document list to update."
    )

st.sidebar.divider()

# --------------------------------------------------
# Sidebar: document inventory
# --------------------------------------------------

st.sidebar.header("Knowledge base")

if st.sidebar.button(
    "Refresh document list",
    disabled=not api_available,
):
    st.session_state.refresh_documents = True

if api_available:
    try:
        response = api_request(
            "GET",
            "/documents",
            timeout=15,
        )
        response.raise_for_status()

        document_data = response.json()
        documents = document_data.get("documents", [])

        st.sidebar.metric(
            "Indexed documents",
            document_data.get("total_documents", 0),
        )

        for document in documents:

            with st.sidebar.expander(
                document.get("source", "Unknown document")
            ):
                st.write(
                    "Document ID:",
                    document.get("document_id"),
                )
                st.write(
                    "Type:",
                    document.get("file_type"),
                )
                st.write(
                    "Status:",
                    document.get("status"),
                )
                st.write(
                    "Chunks:",
                    document.get("chunk_count"),
                )
                st.write(
                    "Document hash:",
                    document.get("document_hash"),
                )

                document_id = document.get("document_id")

                if can_delete and st.button(
                    "Delete document",
                    key=f"delete_{document_id}",
                ):
                    st.session_state.pending_delete = document_id
                    st.rerun()

    except requests.RequestException as exc:
        st.sidebar.error(
            f"Could not load documents: {exc}"
        )

# --------------------------------------------------
# Delete confirmation
# --------------------------------------------------

if "pending_delete" in st.session_state:

    st.warning(
        "You requested deletion of a document. "
        "This permanently removes its indexed chunks "
        "from the hybrid Qdrant collection."
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Confirm deletion"):
            document_id = st.session_state.pending_delete

            try:
                response = api_request(
                    "DELETE",
                    f"/documents/{document_id}",
                    timeout=30,
                )
                response.raise_for_status()

                st.success("Document deleted.")
                del st.session_state.pending_delete
                st.rerun()

            except requests.RequestException as exc:
                st.error(f"Deletion failed: {exc}")

    with col2:
        if st.button("Cancel deletion"):
            del st.session_state.pending_delete
            st.rerun()

st.sidebar.divider()

if st.sidebar.button("Clear conversation"):
    st.session_state.messages = []
    st.rerun()

# --------------------------------------------------
# Main area: user management (admins only)
# --------------------------------------------------


def _error_detail(response):
    """Readable message from a FastAPI error response."""

    try:
        detail = response.json().get("detail")
    except ValueError:
        return f"HTTP {response.status_code}"

    if isinstance(detail, list):
        # Pydantic validation errors: [{"loc": [...], "msg": "..."}]
        return "; ".join(
            f"{error['loc'][-1]}: {error['msg']}" for error in detail
        )

    return detail or f"HTTP {response.status_code}"


def _set_notice(message):
    st.session_state.user_admin_notice = message


def render_user_management():

    st.header("User management")
    st.caption(
        "Users are created in your own organization. "
        "Changes take effect on the user's next request."
    )

    notice = st.session_state.pop("user_admin_notice", None)
    if notice:
        st.success(notice)

    try:
        roles_response = api_request("GET", "/users/roles", timeout=15)
        users_response = api_request("GET", "/users", timeout=15)
    except requests.RequestException as exc:
        st.error(f"Could not load users: {exc}")
        return

    for response in (roles_response, users_response):
        if response.status_code != 200:
            st.error(f"Could not load users: {_error_detail(response)}")
            return

    roles = roles_response.json()["roles"]
    role_names = [role["role"] for role in roles]
    users = users_response.json()["users"]

    st.dataframe(
        [
            {
                "Email": user["email"],
                "Role": user["role"],
                "Active": user["is_active"],
                "Created": user["created_at"][:19].replace("T", " "),
            }
            for user in users
        ],
        hide_index=True,
    )

    with st.expander("What each role can do"):
        st.dataframe(
            [
                {
                    "Role": role["role"],
                    "Permissions": ", ".join(role["permissions"]),
                }
                for role in roles
            ],
            hide_index=True,
        )

    create_column, edit_column = st.columns(2, gap="large")

    with create_column:
        st.subheader("Add user")

        with st.form("create_user", clear_on_submit=True):
            email = st.text_input("Email")
            password = st.text_input(
                "Initial password",
                type="password",
                help="At least 12 characters. Share it with the user "
                "through a secure channel.",
            )
            confirm = st.text_input("Confirm password", type="password")
            role = st.selectbox(
                "Role",
                role_names,
                index=role_names.index("viewer"),
            )
            submitted = st.form_submit_button("Create user")

        if submitted:
            if not email or not password:
                st.error("Email and password are required.")
            elif password != confirm:
                st.error("The passwords do not match.")
            elif len(password) < 12:
                st.error("The password must have at least 12 characters.")
            else:
                try:
                    response = api_request(
                        "POST",
                        "/users",
                        json={
                            "email": email,
                            "password": password,
                            "role": role,
                        },
                        timeout=30,
                    )
                except requests.RequestException as exc:
                    st.error(f"Could not create the user: {exc}")
                else:
                    if response.status_code == 201:
                        _set_notice(
                            f"Created {response.json()['email']} as {role}."
                        )
                        st.rerun()
                    else:
                        st.error(
                            "Could not create the user: "
                            f"{_error_detail(response)}"
                        )

    with edit_column:
        st.subheader("Change role or access")

        others = [user for user in users if user["id"] != current_user["id"]]

        if not others:
            st.caption("There are no other users in your organization yet.")
            return

        emails_by_id = {user["id"]: user["email"] for user in others}
        selected_id = st.selectbox(
            "User",
            list(emails_by_id),
            format_func=emails_by_id.get,
            key="edit_user",
        )
        selected = next(user for user in others if user["id"] == selected_id)

        # Keys include the user ID so the inputs reset to the selected
        # user's current values when the selection changes.
        with st.form(f"edit_user_{selected['id']}"):
            new_role = st.selectbox(
                "Role",
                role_names,
                index=role_names.index(selected["role"]),
            )
            new_active = st.checkbox(
                "Active (can sign in)",
                value=selected["is_active"],
                help="Disabling a user also signs them out everywhere.",
            )
            saved = st.form_submit_button("Save changes")

        if saved:
            changes = {}
            if new_role != selected["role"]:
                changes["role"] = new_role
            if new_active != selected["is_active"]:
                changes["is_active"] = new_active

            if not changes:
                st.info("Nothing changed.")
            else:
                try:
                    response = api_request(
                        "PATCH",
                        f"/users/{selected['id']}",
                        json=changes,
                        timeout=30,
                    )
                except requests.RequestException as exc:
                    st.error(f"Could not update the user: {exc}")
                else:
                    if response.status_code == 200:
                        _set_notice(f"Updated {selected['email']}.")
                        st.rerun()
                    else:
                        st.error(
                            "Could not update the user: "
                            f"{_error_detail(response)}"
                        )


if view == "User management":
    render_user_management()
    st.stop()

# --------------------------------------------------
# Main area: chat history
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            if message.get("pii_redacted"):
                st.caption("Personal information was removed from this answer.")

            st.caption(
                f"Retrieval: {message.get('retrieval_method', 'unknown')}"
            )

            sources = message.get("sources", [])

            if sources:
                with st.expander("Retrieved sources"):

                    for source in sources:

                        st.markdown(
                            f"**{source.get('source_id', 'Source')}**"
                        )

                        st.write(
                            "File:",
                            source.get("source", "Unknown"),
                        )

                        st.write(
                            "Chunk position:",
                            source.get("start_index", "Unknown"),
                        )

                        st.write(
                            "Hybrid RRF score:",
                            source.get("hybrid_score", "Unknown"),
                        )

                        st.write(
                            "Cross-encoder score:",
                            source.get("rerank_score", "Unknown"),
                        )

# --------------------------------------------------
# Main area: query
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about your knowledge base..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Retrieving context and generating answer..."
        ):

            try:
                response = api_request(
                    "POST",
                    "/query",
                    json={
                        "question": question,
                        "top_k": top_k,
                    },
                    timeout=REQUEST_TIMEOUT,
                )

                response.raise_for_status()
                result = response.json()

                answer = result.get(
                    "answer",
                    "No answer returned.",
                )

                sources = result.get("sources", [])

                st.markdown(answer)

                if result.get("pii_redacted"):
                    st.caption("Personal information was removed from this answer.")

                st.caption(
                    f"Retrieval: {result.get('retrieval_method')}"
                    f" | Candidates: {result.get('candidates_retrieved')}"
                    f" | Final chunks: {result.get('final_context_count')}"
                )

                if sources:

                    with st.expander("Retrieved sources"):

                        for source in sources:

                            st.markdown(
                                f"**{source.get('source_id')}**"
                            )

                            st.write(
                                "File:",
                                source.get("source"),
                            )

                            st.write(
                                "Hybrid RRF score:",
                                source.get("hybrid_score"),
                            )

                            st.write(
                                "Cross-encoder score:",
                                source.get("rerank_score"),
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "retrieval_method": result.get(
                        "retrieval_method"
                    ),
                    "pii_redacted": result.get("pii_redacted", False),
                })

            except requests.RequestException as exc:

                error_message = f"API request failed: {exc}"
                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                })
