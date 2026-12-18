from multi_agent.coordinator import run_multi_agent_system
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os
from ollama_explainer import generate_student_explanation
from database import (
    initialize_database,
    save_intervention,
    get_interventions,
    update_intervention_status,

    save_progress_review,
    get_progress_reviews,
    save_agent_plan,
    get_agent_plans
)

from recommendations import generate_recommendations

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="StudentGuard AI",
    page_icon="🎓",
    layout="wide"
)

# --------------------------------
# LOAD TRAINED MODEL
# --------------------------------
# Initialize local counseling database
initialize_database()
@st.cache_resource
def load_model():

    saved_data = joblib.load(
        "models/dropout_model.pkl"
    )

    return saved_data["model"], saved_data["feature_columns"]


# --------------------------------
# PAGE HEADER
# --------------------------------

st.title("🎓 StudentGuard AI")
st.subheader(
    "AI-Based Early Dropout Prediction "
    "and Intelligent Student Support System"
)

st.caption(
    "Engineering Student Academic Risk Analysis "
    "| Faculty Decision Support"
)

st.warning(
    "Prototype notice: Current model uses simulated dropout labels. "
    "Its predictions are for demonstration only and are not "
    "validated real-world dropout probabilities."
)

# --------------------------------
# SIDEBAR
# --------------------------------


page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Upload Student Data",
        "Student Risk Analysis",
        "Counseling Recommendations",
        "Intervention Tracking",
        "Student Progress Tracking",
        "Multi-Agent Intelligence"
    ]
)


# --------------------------------
# LOAD MODEL AND DATA
# --------------------------------

try:
    model, feature_columns = load_model()

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


required_columns = [
    "student_id",
    "branch",
    "attendance",
    "internal_marks",
    "cgpa",
    "backlogs",
    "assignment_rate",
    "lab_performance",
    "previous_sgpa",
    "lms_activity"
]


def prepare_student_data(df):

    df = df.copy()

    # Check required columns
    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    # Convert numerical columns
    numeric_columns = [
        "attendance",
        "internal_marks",
        "cgpa",
        "backlogs",
        "assignment_rate",
        "lab_performance",
        "previous_sgpa",
        "lms_activity"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

        df[col] = df[col].fillna(
            df[col].median()
        )

    df["branch"] = df["branch"].fillna("Unknown")

    # Prepare ML input
    X = df[
        [
            "branch",
            "attendance",
            "internal_marks",
            "cgpa",
            "backlogs",
            "assignment_rate",
            "lab_performance",
            "previous_sgpa",
            "lms_activity"
        ]
    ].copy()

    X = pd.get_dummies(
        X,
        columns=["branch"],
        dtype=int
    )

    X = X.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Generate predictions
    df["dropout_probability"] = (
        model.predict_proba(X)[:, 1] * 100
    )

    def classify_risk(probability):

        if probability >= 60:
            return "High Risk"

        elif probability >= 30:
            return "Medium Risk"

        return "Low Risk"

    df["risk_level"] = df[
        "dropout_probability"
    ].apply(classify_risk)

    return df


# --------------------------------
# LOAD DEFAULT DATASET
# --------------------------------

if "student_data" not in st.session_state:

    st.session_state.student_data = pd.read_csv(
        "data/student_data.csv"
    )

    st.session_state.data_source = "Synthetic demonstration data"


# --------------------------------
# UPLOAD STUDENT DATA
# --------------------------------

if page == "Upload Student Data":

    st.header("📂 Upload Student Academic Records")

    st.write(
        "Upload a CSV containing the required engineering "
        "student academic information."
    )

    uploaded_file = st.file_uploader(
        "Choose Student CSV",
        type=["csv"]
    )

    st.info(
        "Required columns: student_id, branch, attendance, "
        "internal_marks, cgpa, backlogs, assignment_rate, "
        "lab_performance, previous_sgpa, lms_activity"
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(uploaded_file)

            processed_df = prepare_student_data(
                uploaded_df
            )

            st.session_state.student_data = uploaded_df
            st.session_state.data_source = "Uploaded CSV"

            st.success("Student data uploaded successfully!")

            st.write("Preview of uploaded records:")
            st.dataframe(uploaded_df.head(10))

            st.write(
                "Total records:",
                len(uploaded_df)
            )

        except Exception as e:

            st.error(str(e))

# --------------------------------
# PREPARE CURRENT DATA
# --------------------------------

try:

    students = prepare_student_data(
        st.session_state.student_data
    )

except Exception as e:

    st.error(f"Data processing failed: {e}")
    st.stop()


# --------------------------------
# DASHBOARD
# --------------------------------

if page == "Dashboard":

    st.header("📊 Student Risk Dashboard")

    st.caption(
        f"Data source: {st.session_state.data_source}"
    )

    total_students = len(students)

    high_risk = (
        students["risk_level"] == "High Risk"
    ).sum()

    medium_risk = (
        students["risk_level"] == "Medium Risk"
    ).sum()

    low_risk = (
        students["risk_level"] == "Low Risk"
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", total_students)
    col2.metric("High Risk", high_risk)
    col3.metric("Medium Risk", medium_risk)
    col4.metric("Low Risk", low_risk)

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Risk Distribution")

        risk_counts = students[
            "risk_level"
        ].value_counts().reset_index()

        risk_counts.columns = [
            "Risk Level",
            "Students"
        ]

        fig = px.pie(
            risk_counts,
            names="Risk Level",
            values="Students",
            hole=0.45,
            title="Student Risk Categories"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Branch-wise Risk Analysis")

        branch_risk = students.groupby(
            "branch"
        )["dropout_probability"].mean().reset_index()

        fig = px.bar(
            branch_risk,
            x="branch",
            y="dropout_probability",
            title="Average Model Score by Branch",
            labels={
                "branch": "Engineering Branch",
                "dropout_probability": "Average Model Score (%)"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Students Requiring Faculty Review")

    priority_students = students[
        students["risk_level"] == "High Risk"
    ].sort_values(
        "dropout_probability",
        ascending=False
    )

    st.dataframe(
        priority_students[
            [
                "student_id",
                "branch",
                "attendance",
                "cgpa",
                "backlogs",
                "dropout_probability",
                "risk_level"
            ]
        ],
        use_container_width=True
    )


# --------------------------------
# INDIVIDUAL STUDENT ANALYSIS
# --------------------------------

elif page == "Student Risk Analysis":

    st.header("🔍 Individual Student Risk Analysis")

    selected_student = st.selectbox(
        "Select Student ID",
        students["student_id"].astype(str).tolist()
    )

    student = students[
        students["student_id"].astype(str)
        == selected_student
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dropout Model Score",
        f"{student['dropout_probability']:.2f}%"
    )

    col2.metric(
        "Risk Category",
        student["risk_level"]
    )

    col3.metric(
        "Active Backlogs",
        int(student["backlogs"])
    )

    st.divider()

    st.subheader("Academic Details")

    a, b, c = st.columns(3)

    a.metric("Attendance", f"{student['attendance']}%")
    b.metric("Internal Marks", student["internal_marks"])
    c.metric("CGPA", student["cgpa"])

    a, b, c = st.columns(3)

    a.metric("Previous SGPA", student["previous_sgpa"])
    b.metric("Lab Performance", student["lab_performance"])
    c.metric("Assignment Completion", f"{student['assignment_rate']}%")

    st.divider()

    st.subheader("Recommended Support")

    recommendations = generate_recommendations(
        student.to_dict()
    )

    for item in recommendations:

        st.write("📌", item)

    st.divider()

    st.subheader("🤖 AI Academic Explanation")

    st.write(
        "Generate an AI-powered explanation of this "
        "student's academic warning signs and support needs."
    )

    if st.button(
        "Generate AI Explanation",
        key=f"ai_explanation_{selected_student}"
    ):

        with st.spinner(
            "Qwen AI is analyzing academic indicators..."
        ):

            explanation = generate_student_explanation(
                student.to_dict()
            )

            st.session_state[
                f"explanation_{selected_student}"
            ] = explanation

    explanation_key = f"explanation_{selected_student}"

    if explanation_key in st.session_state:

        st.markdown("### AI Generated Analysis")

        st.write(
            st.session_state[explanation_key]
        )

        st.caption(
            "AI-generated suggestions require faculty verification."
        )



# --------------------------------
# COUNSELING RECOMMENDATIONS
# --------------------------------

elif page == "Counseling Recommendations":

    st.header("🤝 Student Counseling and Support")

    high_priority = students[
        students["risk_level"] == "High Risk"
    ]

    if high_priority.empty:

        st.success("No high-risk students in this dataset.")

    else:

        for _, student in high_priority.iterrows():

            with st.expander(
                f"Student {student['student_id']} "
                f"- {student['dropout_probability']:.1f}% model score"
            ):

                recommendations = generate_recommendations(
                    student.to_dict()
                )

                for item in recommendations:
                    st.write("📌", item)

                st.write(
                    "**Suggested action:** Faculty mentor review"
                )

                st.write(
                    "**Follow-up:** Schedule a progress review"
                )



# --------------------------------
# INTERVENTION TRACKING
# --------------------------------
elif page == "Intervention Tracking":

    st.header("📋 Student Intervention Tracking")

    st.write(
        "Record faculty mentoring, academic support "
        "and student follow-up activities."
    )

    # Select student
    student_ids = students[
        "student_id"
    ].astype(str).tolist()

    selected_id = st.selectbox(
        "Select Student",
        student_ids
    )

    # Counseling form
    st.subheader("Record New Intervention")

    with st.form("intervention_form"):

        faculty_name = st.text_input(
            "Faculty Mentor Name"
        )

        intervention = st.text_area(
            "Support / Intervention Provided"
        )

        followup_date = st.date_input(
            "Follow-up Date"
        )

        submitted = st.form_submit_button(
            "Save Intervention"
        )

        if submitted:

            if not faculty_name.strip():
                st.error("Please enter faculty name.")

            elif not intervention.strip():
                st.error("Please enter intervention details.")

            else:

                save_intervention(
                    selected_id,
                    faculty_name.strip(),
                    intervention.strip(),
                    followup_date.isoformat()
                )

                st.success(
                    "Intervention saved successfully!"
                )

    st.divider()

    # Display intervention history
    st.subheader("Previous Intervention Records")

    records = get_interventions()

    if records:

        for record in records:

            (
                record_id,
                student_id,
                faculty,
                action,
                date,
                status,
                created_at
            ) = record

            with st.expander(
                f"{student_id} | {status} | Follow-up: {date}"
            ):

                st.write("Faculty Mentor:", faculty)
                st.write("Intervention:", action)
                st.write("Created At:", created_at)

                if status == "Pending":

                    if st.button(
                        "Mark as Completed",
                        key=f"complete_{record_id}"
                    ):

                        update_intervention_status(
                            record_id,
                            "Completed"
                        )

                        st.success(
                            "Intervention marked completed!"
                        )

                        st.rerun()

    else:

        st.info(
            "No intervention records available yet."
        )
        st.sidebar.divider()
        st.sidebar.caption(
            "StudentGuard AI | Engineering Student Support"
        )
        
    st.sidebar.divider()

    st.sidebar.caption(
        "StudentGuard AI | Engineering Student Support"
    )

# --------------------------------
# STUDENT PROGRESS TRACKING
# --------------------------------

elif page == "Student Progress Tracking":

    st.header("📈 Student Academic Progress Tracking")

    st.write(
        "Monitor academic improvement after faculty "
        "interventions and counseling."
    )

    student_ids = students[
        "student_id"
    ].astype(str).tolist()

    selected_id = st.selectbox(
        "Select Student",
        student_ids,
        key="progress_student"
    )

    st.subheader("Record Academic Progress")

    with st.form("progress_form"):

        attendance = st.number_input(
            "Updated Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        cgpa = st.number_input(
            "Updated CGPA",
            min_value=0.0,
            max_value=10.0,
            value=6.0
        )

        backlogs = st.number_input(
            "Current Active Backlogs",
            min_value=0,
            step=1,
            value=0
        )

        internal_marks = st.number_input(
            "Updated Internal Marks",
            min_value=0.0,
            max_value=100.0,
            value=60.0
        )

        faculty_notes = st.text_area(
            "Faculty Observations"
        )

        review_date = st.date_input(
            "Review Date"
        )

        submitted = st.form_submit_button(
            "Save Progress Review"
        )

        if submitted:

            save_progress_review(
                selected_id,
                attendance,
                cgpa,
                int(backlogs),
                internal_marks,
                faculty_notes,
                review_date.isoformat()
            )

            st.success(
                "Student progress saved successfully!"
            )

    st.divider()

    st.subheader("Academic Progress History")

    records = get_progress_reviews(selected_id)

    if records:

        progress_df = pd.DataFrame(
            records,
            columns=[
                "ID",
                "Student ID",
                "Attendance",
                "CGPA",
                "Backlogs",
                "Internal Marks",
                "Faculty Notes",
                "Review Date",
                "Created At"
            ]
        )

        st.dataframe(
            progress_df,
            use_container_width=True
        )

        st.subheader("Attendance Improvement")

        st.line_chart(
            progress_df.set_index("Review Date")[
                ["Attendance"]
            ]
        )

        st.subheader("CGPA Progress")

        st.line_chart(
            progress_df.set_index("Review Date")[
                ["CGPA"]
            ]
        )

        st.subheader("Internal Marks Progress")

        st.line_chart(
            progress_df.set_index("Review Date")[
                ["Internal Marks"]
            ]
        )

    else:

        st.info(
            "No progress reviews available for this student yet."
        )


# --------------------------------
# MULTI-AGENT INTELLIGENCE
# --------------------------------

elif page == "Multi-Agent Intelligence":

    st.header("🤖 Multi-Agent Student Intelligence")

    st.write(
        "Agent 1 uses the trained Random Forest model to estimate "
        "academic risk. Agent 2 retrieves relevant guidance from "
        "the ChromaDB knowledge base and generates a support plan "
        "using the local Qwen model."
    )

    st.info(
        "Demonstration knowledge base: general student-support guidance, "
        "not verified institutional policy. Predictions use simulated "
        "training labels and are not validated real-world probabilities."
    )

    if students.empty:
        st.warning("No student records are available. Upload a CSV first.")
    else:
        selected_multi_student = st.selectbox(
            "Select Student",
            students["student_id"].astype(str).tolist(),
            key="multi_agent_student"
        )

        selected_row = students[
            students["student_id"].astype(str) == selected_multi_student
        ].iloc[0]

        student_input = selected_row.to_dict()

        st.subheader("Selected Student Academic Profile")
        profile_col1, profile_col2, profile_col3, profile_col4 = st.columns(4)
        profile_col1.metric("Attendance", f"{student_input['attendance']}%")
        profile_col2.metric("CGPA", f"{student_input['cgpa']}")
        profile_col3.metric("Backlogs", int(student_input["backlogs"]))
        profile_col4.metric("Internal Marks", f"{student_input['internal_marks']}")

        if st.button(
            "🚀 Run Multi-Agent Analysis",
            type="primary",
            key="run_multi_agent"
        ):
            with st.spinner(
                "Agent 1 is predicting risk and Agent 2 is retrieving evidence..."
            ):
                try:
                    multi_result = run_multi_agent_system(student_input)

                    # Extract Agent 1 results
                    risk_info = multi_result["risk_analysis"]

                    # Save complete multi-agent analysis in SQLite
                    save_agent_plan(
                        student_id=str(selected_multi_student),
                        risk_level=risk_info["risk_level"],
                        dropout_probability=risk_info["dropout_probability"],
                        support_plan=multi_result.get("support_plan", ""),
                        intervention_plan=multi_result.get("intervention_plan", ""),
                        sources=", ".join(multi_result.get("sources", []))
                    )

                    # Store results in Streamlit session
                    st.session_state["multi_agent_result"] = multi_result
                    st.session_state["multi_agent_result_student"] = selected_multi_student

                    st.success("AI-generated intervention plan saved successfully!")

                except Exception as e:
                    st.error(f"Multi-agent analysis failed: {e}")
                    st.stop()

        if (
            "multi_agent_result" in st.session_state
            and st.session_state.get("multi_agent_result_student")
            == selected_multi_student
        ):
            multi_result = st.session_state["multi_agent_result"]
            risk_result = multi_result["risk_analysis"]

            st.divider()
            st.subheader("Agent 1 — Student Risk Intelligence")

            risk_col1, risk_col2 = st.columns(2)
            risk_col1.metric(
                "Predicted Risk Level",
                risk_result["risk_level"]
            )
            risk_col2.metric(
                "Model-estimated Dropout Probability",
                f"{risk_result['dropout_probability']}%"
            )

            st.caption(
                "This probability is a model output based on synthetic "
                "demonstration labels; it is not a validated real-world "
                "dropout probability."
            )

            st.divider()
            st.subheader("Agent 2 — RAG Knowledge & Support Agent")
            st.markdown(multi_result["support_plan"])

            st.divider()
            st.subheader("📚 Retrieved Knowledge Sources")
            st.divider()
            st.subheader("🧠 Agent 3 – Intelligent Intervention Planner")
            st.markdown(
                multi_result["intervention_plan"]
                )
            st.info(
                "This intervention plan is generated using the "
                "student risk prediction and RAG-retrieved evidence. "
                "Faculty approval is required before implementation."
                )


            for source in multi_result.get("sources", []):
                st.write(f"📄 {source}")

            with st.expander("View retrieved document evidence"):
                for index, doc in enumerate(
                    multi_result.get("retrieved_docs", []), start=1
                ):
                    st.markdown(
                        f"**Evidence {index} — {doc['source']} "
                        f"(chunk {doc['chunk']})**"
                    )
                    st.write(doc["text"])
                    st.divider()

            st.warning(
                "All generated recommendations are advisory. Faculty must "
                "verify the student's circumstances and approve any intervention."
            )
