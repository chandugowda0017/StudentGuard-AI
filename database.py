
import sqlite3
from datetime import datetime


DATABASE_NAME = "student_support.db"


def get_connection():
    connection = sqlite3.connect(DATABASE_NAME)
    return connection


def initialize_database():

    connection = get_connection()
    cursor = connection.cursor()

    # Existing faculty interventions table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interventions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            faculty_name TEXT NOT NULL,
            intervention TEXT NOT NULL,
            followup_date TEXT,
            status TEXT DEFAULT 'Pending',
            created_at TEXT
        )
    """)

    # Existing student progress reviews table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS progress_reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            attendance REAL,
            cgpa REAL,
            backlogs INTEGER,
            internal_marks REAL,
            faculty_notes TEXT,
            review_date TEXT,
            created_at TEXT
        )
    """)

    # NEW: Complete AI-generated intervention plans
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_plans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            risk_level TEXT,
            dropout_probability REAL,
            support_plan TEXT,
            intervention_plan TEXT,
            sources TEXT,
            approval_status TEXT DEFAULT 'Awaiting Approval',
            created_at TEXT
        )
    """)

    connection.commit()
    connection.close()


# Save individual faculty intervention
def save_intervention(
    student_id,
    faculty_name,
    intervention,
    followup_date
):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO interventions (
            student_id,
            faculty_name,
            intervention,
            followup_date,
            status,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        student_id,
        faculty_name,
        intervention,
        followup_date,
        "Pending",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    connection.commit()
    connection.close()


def get_interventions(student_id=None):

    connection = get_connection()
    cursor = connection.cursor()

    if student_id:
        cursor.execute("""
            SELECT * FROM interventions
            WHERE student_id = ?
            ORDER BY id DESC
        """, (student_id,))
    else:
        cursor.execute("""
            SELECT * FROM interventions
            ORDER BY id DESC
        """)

    records = cursor.fetchall()
    connection.close()

    return records


def update_intervention_status(record_id, status):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        UPDATE interventions
        SET status = ?
        WHERE id = ?
    """, (status, record_id))

    connection.commit()
    connection.close()


# Save student progress review
def save_progress_review(
    student_id,
    attendance,
    cgpa,
    backlogs,
    internal_marks,
    faculty_notes,
    review_date
):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO progress_reviews (
            student_id,
            attendance,
            cgpa,
            backlogs,
            internal_marks,
            faculty_notes,
            review_date,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        student_id,
        attendance,
        cgpa,
        backlogs,
        internal_marks,
        faculty_notes,
        review_date,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    connection.commit()
    connection.close()


def get_progress_reviews(student_id):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM progress_reviews
        WHERE student_id = ?
        ORDER BY review_date ASC, id ASC
    """, (student_id,))

    records = cursor.fetchall()
    connection.close()

    return records


# NEW: Save complete multi-agent analysis
def save_agent_plan(
    student_id,
    risk_level,
    dropout_probability,
    support_plan,
    intervention_plan,
    sources
):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO agent_plans (
            student_id,
            risk_level,
            dropout_probability,
            support_plan,
            intervention_plan,
            sources,
            approval_status,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        student_id,
        risk_level,
        dropout_probability,
        support_plan,
        intervention_plan,
        sources,
        "Awaiting Approval",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    connection.commit()
    connection.close()


# NEW: Retrieve saved AI-generated plans
def get_agent_plans(student_id=None):

    connection = get_connection()
    cursor = connection.cursor()

    if student_id:
        cursor.execute("""
            SELECT *
            FROM agent_plans
            WHERE student_id = ?
            ORDER BY id DESC
        """, (student_id,))
    else:
        cursor.execute("""
            SELECT *
            FROM agent_plans
            ORDER BY id DESC
        """)

    records = cursor.fetchall()
    connection.close()

    return records
