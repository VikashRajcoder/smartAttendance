
import sqlite3
import os

# Database location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "attendance.db")


def connect_db():
    return sqlite3.connect(DB_PATH)


# Create database tables
def create_tables():

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            student_id TEXT PRIMARY KEY,
            student_name TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            date TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY(student_id) REFERENCES students(student_id),
            UNIQUE(student_id, date)
        )
    """)

    conn.commit()
    conn.close()


# Add a new student
def add_student(student_id, student_name):

    conn = connect_db()
    cursor = conn.cursor()

    try:
        cursor.execute(
            "INSERT INTO students VALUES (?, ?)",
            (student_id, student_name)
        )

        conn.commit()
        print("Student added successfully!")
        return True

    except sqlite3.IntegrityError:
        print("Student ID already exists!")
        return False

    finally:
        conn.close()


# Display all students
def show_students():

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM students")
    students = cursor.fetchall()

    print("\n--- Registered Students ---")

    for student in students:
        print("ID:", student[0], "| Name:", student[1])

    conn.close()


if __name__ == "__main__":
    create_tables()
    print("Database created successfully!")
