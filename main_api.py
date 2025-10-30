git """
Main application with API-based analyzer integration
"""

import os
import sys
import datetime
from dotenv import load_dotenv

# Load environment variables from .env file (if it exists)
load_dotenv()

# Import the APIAnalyzer
from src.api_analyzer import APIAnalyzer
from src.database import get_db_connection
from src.database import save_diary_entry, save_analysis_report
from src.personas import get_all_personas
from src.analysis import get_persona_analysis

def print_message(message):
    """Print formatted message"""
    print(message)

def is_valid_question(question_text):
    """Validate question input"""
    if not question_text.strip():
        return False, "Question cannot be empty."
    if len(question_text) < 5:
        return False, "Question is too short. Please provide more details."
    return True, ""

def api_analysis_flow(username):
    """API-based analysis flow"""
    print_message("\nAPI-Enhanced Analysis Mode")
    print_message("Using OpenAI API for enhanced persona prediction.")
    
    question_text = input("Your question: ")
    
    # Input validation
    is_valid, error_message = is_valid_question(question_text)
    if not is_valid:
        print_message(f"AI: Input Error: {error_message}")
        return 
        
    # Store the user's question in the database
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO questions (username, question_text, timestamp) VALUES (?, ?, ?)",
                   (username, question_text, str(datetime.datetime.now())))
    question_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    print_message("\nAI: Running API-enhanced analysis...")
    
    try:
        # Check if API key is available
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print_message("⚠️ OPENAI_API_KEY not found. Please set your API key.")
            print_message("Falling back to standard analysis...")
            return
            
        # Use API analyzer
        analyzer = APIAnalyzer()
        result = analyzer.analyze_question_api(question_text)
        
        # Display results
        print_message(f"\n--- API-Enhanced Analysis ---")
        print_message(f"Primary Persona: {result['primary_persona']}")
        print_message(f"Confidence: {result['confidence']:.1%}")
        print_message(f"Method: {result['method']}")
        print_message(f"\nAnalysis:\n{result['analysis']}")
        
        # Get enhanced conclusion
        synthesis = analyzer.get_enhanced_conclusion(result)
        
        print_message(f"\n--- ENHANCED FINAL VERDICT ---")
        print_message(synthesis['message'])
        print_message(f"Core Insight: {synthesis['keyInsight']}")
        print_message(f"Confidence Score: {synthesis['proximity']:.0f}%")
        print_message(f"Method: {synthesis['method']}")

        # Generate recommended decisions (persona-based)
        recommendations = analyzer.get_recommended_decisions(result, question_text)
        print_message("\n--- RECOMMENDED DECISIONS ---")
        print_message(f"Rationale: {recommendations['rationale']}")
        for i, rec in enumerate(recommendations['recommendations'], 1):
            print_message(f"{i}. {rec}")
        
        # Store analysis report and diary entries
        conn = get_db_connection()
        conn.close()  # we will use helpers that create tables if needed
        timestamp = str(datetime.datetime.now())
        save_analysis_report(
            question_id,
            result['primary_persona'],
            float(result['confidence']),
            result['method'],
            result['analysis'],
            synthesis['message'],
            synthesis['keyInsight'],
            float(synthesis['proximity']),
            timestamp
        )
        for rec in recommendations['recommendations']:
            save_diary_entry(username, question_id, rec, recommendations['rationale'], timestamp)
        
        # Export to markdown files (reports/ and diaries/)
        try:
            os.makedirs("reports", exist_ok=True)
            os.makedirs("diaries", exist_ok=True)
            report_path = os.path.join("reports", f"{question_id}_analysis.md")
            diary_path = os.path.join("diaries", f"{question_id}_diary.md")
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(f"# Analysis Report for Question {question_id}\n\n")
                f.write(f"- Persona: {result['primary_persona']}\n")
                f.write(f"- Confidence: {result['confidence']:.1%}\n")
                f.write(f"- Method: {result['method']}\n")
                f.write(f"- Timestamp: {timestamp}\n\n")
                f.write("## Analysis\n\n")
                f.write(result['analysis'] + "\n\n")
                f.write("## Enhanced Conclusion\n\n")
                f.write(synthesis['message'] + "\n\n")
                f.write(f"**Core Insight:** {synthesis['keyInsight']}\n\n")
                f.write(f"**Confidence Score:** {synthesis['proximity']:.0f}%\n")
            with open(diary_path, "w", encoding="utf-8") as f:
                f.write(f"# Diary for Question {question_id}\n\n")
                f.write(f"## Rationale\n\n{recommendations['rationale']}\n\n")
                f.write("## Recommended Decisions\n\n")
                for i, rec in enumerate(recommendations['recommendations'], 1):
                    f.write(f"{i}. {rec}\n")
        except Exception as file_err:
            print_message(f"Warning: could not export markdown files: {file_err}")

        print_message(f"\nAI: Analysis report, diary entries, and markdown files saved.")
        
        # Store analysis
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT INTO perspectives (question_id, persona_name, analysis_text) VALUES (?, ?, ?)",
                       (question_id, result['primary_persona'], result['analysis']))
        conn.commit()
        conn.close()
        
        print_message(f"\nAI: API-enhanced analysis complete!")
        
        # Ask for feedback
        feedback_choice = input("\nWas this analysis helpful? (y/n/skip): ").strip().lower()
        if feedback_choice in ['y', 'yes']:
            print_message("Thank you! Your feedback is appreciated.")
        
    except Exception as e:
        print_message(f"API analysis failed: {e}")
        print_message("Falling back to standard analysis...")

def simple_all_personas_flow(username):
    print_message("\nSimple All-Personas Analysis Mode")
    print_message("No API/LLM used; concise outputs for each persona.")

    question_text = input("Your question: ")

    is_valid, error_message = is_valid_question(question_text)
    if not is_valid:
        print_message(f"AI: Input Error: {error_message}")
        return

    # Store the user's question
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO questions (username, question_text, timestamp) VALUES (?, ?, ?)",
        (username, question_text, str(datetime.datetime.now()))
    )
    question_id = cursor.lastrowid
    conn.commit()
    conn.close()

    print_message("\nAI: Running simple analysis across all personas...")

    personas = [p.name for p in get_all_personas()]
    # Ensure we print the four core personas in consistent order if present
    preferred_order = ["The Artist", "The Philosopher", "The Engineer", "The Empath"]
    ordered = [p for p in preferred_order if p in personas]
    ordered += [p for p in personas if p not in ordered]

    DEFAULTS = {
        "The Artist": "Prioritize inspiring narrative and user delight; choose the path that feels meaningful.",
        "The Philosopher": "Clarify first principles, define success criteria and ethical implications.",
        "The Engineer": "Assess feasibility, cost, and scalability; start with the smallest viable system.",
        "The Empath": "Focus on user impact, trust, and clarity; reduce friction and confusion."
    }

    results = []
    for persona_name in ordered:
        analysis_text, relevance_score = get_persona_analysis(persona_name, question_text)
        # Keep output concise: show top 3 lines
        lines = [ln.strip() for ln in analysis_text.split("\n") if ln.strip()]
        concise = "\n".join(lines[:3])
        if not concise:
            concise = DEFAULTS.get(persona_name, "Clarify goals, constraints, and trade-offs; pick a reversible path.")
        results.append({
            "persona": persona_name,
            "relevance": relevance_score,
            "analysis": concise
        })
        # Persist perspective
        conn = get_db_connection()
        c = conn.cursor()
        c.execute(
            "INSERT INTO perspectives (question_id, persona_name, analysis_text) VALUES (?, ?, ?)",
            (question_id, persona_name, concise)
        )
        conn.commit()
        conn.close()

    # Print all personas
    print_message("\n--- All Personas ---")
    for r in results:
        print_message(f"\n[{r['persona']}] — Relevance: {min(r['relevance']/3.0,1.0):.0%}")
        print_message(r['analysis'])

    # Minimal markdown export (optional but helpful)
    try:
        os.makedirs("reports", exist_ok=True)
        report_path = os.path.join("reports", f"{question_id}_simple_all.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"# All-Personas Report for Question {question_id}\n\n")
            f.write(f"Question: {question_text}\n\n")
            for r in results:
                f.write(f"## {r['persona']} ({min(r['relevance']/3.0,1.0):.0%})\n\n")
                f.write(r['analysis'] + "\n\n")
    except Exception as e:
        print_message(f"Warning: could not export simple report: {e}")

    print_message("\nAI: Simple analysis complete.")

def main():
    """Main application entry point"""
    print_message("\n=== Decision Maker with API Enhancement ===")
    print_message("This application helps analyze questions from different perspectives.")
    
    # Get username
    username = input("Enter your name: ").strip()
    if not username:
        username = "Anonymous"
    
    print_message(f"\nWelcome, {username}!")
    
    # Main application loop
    while True:
        print_message("\n--- Menu ---")
        print_message("1. Ask a question (simple all-personas analysis)")
        print_message("2. Run test questions")
        print_message("3. Exit")
        
        choice = input("\nSelect an option (1-3): ").strip()
        
        if choice == "1":
            simple_all_personas_flow(username)
        elif choice == "2":
            # Run test questions
            from test_api_analyzer import test_api_analyzer
            test_api_analyzer()
        elif choice == "3":
            print_message("\nThank you for using Decision Maker. Goodbye!")
            break
        else:
            print_message("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()