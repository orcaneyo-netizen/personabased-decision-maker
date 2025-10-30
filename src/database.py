import sqlite3

DATABASE_NAME = 'persona_decision.db'

def get_db_connection():
    """Establishes a connection to the SQLite database."""
    conn = sqlite3.connect(DATABASE_NAME)
    return conn

def setup_database():
    """Creates all necessary tables if they don't exist and initializes the admin user."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Table to store user credentials for login
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT NOT NULL
        )
    ''')
    
    # Table to store the user's questions
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY,
            username TEXT NOT NULL,
            question_text TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (username) REFERENCES users(username)
        )
    ''')
    
    # Table to store the perspective from each persona for a specific question
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS perspectives (
            id INTEGER PRIMARY KEY,
            question_id INTEGER NOT NULL,
            persona_name TEXT NOT NULL,
            analysis_text TEXT NOT NULL,
            FOREIGN KEY (question_id) REFERENCES questions(id)
        )
    ''')

    # Diary entries table (recommended decisions)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS diary_entries (
            id INTEGER PRIMARY KEY,
            username TEXT NOT NULL,
            question_id INTEGER NOT NULL,
            recommended_action TEXT NOT NULL,
            rationale TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (username) REFERENCES users(username),
            FOREIGN KEY (question_id) REFERENCES questions(id)
        )
    ''')

    # Analysis reports table (full structured analysis and conclusion)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analysis_reports (
            id INTEGER PRIMARY KEY,
            question_id INTEGER NOT NULL,
            primary_persona TEXT NOT NULL,
            confidence REAL NOT NULL,
            method TEXT NOT NULL,
            analysis_text TEXT NOT NULL,
            conclusion_message TEXT NOT NULL,
            key_insight TEXT NOT NULL,
            proximity REAL NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (question_id) REFERENCES questions(id)
        )
    ''')
    
    # Add an admin user for the first time
    cursor.execute("SELECT COUNT(*) FROM users WHERE username = 'admin'")
    if cursor.fetchone()[0] == 0:
        cursor.execute("INSERT INTO users (username, password) VALUES ('admin', '1234')")
    
    conn.commit()
    conn.close()

def authenticate_user(username, password):
    """Checks if the provided credentials are valid."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT password FROM users WHERE username = ?", (username,))
    result = cursor.fetchone()
    conn.close()
    
    if result and result[0] == password:
        return True
    return False

def create_user(username, password):
    """Inserts a new user into the database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
        conn.commit()
        print(f"User '{username}' created successfully.")
        return True
    except sqlite3.IntegrityError:
        print(f"Error: User '{username}' already exists.")
        return False
    finally:
        conn.close()

def get_user_history(username):
    """Retrieves a detailed history of questions and all perspectives for a user."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT 
            q.id, 
            q.question_text, 
            q.timestamp,
            p.persona_name,
            p.analysis_text
        FROM questions q
        JOIN perspectives p ON q.id = p.question_id
        WHERE q.username = ?
        ORDER BY q.timestamp DESC, q.id, p.persona_name
    ''', (username,))
    
    raw_history = cursor.fetchall()
    conn.close()
    
    history = {}
    for row in raw_history:
        q_id, q_text, timestamp, p_name, p_analysis = row
        if q_id not in history:
            history[q_id] = {'question_text': q_text, 'timestamp': timestamp, 'perspectives': {}}
        history[q_id]['perspectives'][p_name] = p_analysis
        
    return history

# --- New helpers for diary and analysis reports ---

def save_diary_entry(username, question_id, recommended_action, rationale, timestamp):
    """Ensure table exists and insert a diary entry."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS diary_entries (
            id INTEGER PRIMARY KEY,
            username TEXT NOT NULL,
            question_id INTEGER NOT NULL,
            recommended_action TEXT NOT NULL,
            rationale TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (username) REFERENCES users(username),
            FOREIGN KEY (question_id) REFERENCES questions(id)
        )
    ''')
    cursor.execute('''
        INSERT INTO diary_entries (username, question_id, recommended_action, rationale, created_at)
        VALUES (?, ?, ?, ?, ?)
    ''', (username, question_id, recommended_action, rationale, timestamp))
    conn.commit()
    conn.close()


def save_analysis_report(question_id, primary_persona, confidence, method, analysis_text,
                         conclusion_message, key_insight, proximity, timestamp):
    """Ensure table exists and insert a structured analysis report."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analysis_reports (
            id INTEGER PRIMARY KEY,
            question_id INTEGER NOT NULL,
            primary_persona TEXT NOT NULL,
            confidence REAL NOT NULL,
            method TEXT NOT NULL,
            analysis_text TEXT NOT NULL,
            conclusion_message TEXT NOT NULL,
            key_insight TEXT NOT NULL,
            proximity REAL NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (question_id) REFERENCES questions(id)
        )
    ''')
    cursor.execute('''
        INSERT INTO analysis_reports (
            question_id, primary_persona, confidence, method, analysis_text,
            conclusion_message, key_insight, proximity, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (question_id, primary_persona, confidence, method, analysis_text,
          conclusion_message, key_insight, proximity, timestamp))
    conn.commit()
    conn.close()