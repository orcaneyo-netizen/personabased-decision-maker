from src.neural_analyzer import NeuralNetworkAnalyzer


def neural_analysis_flow(username):
    """Neural network analysis flow"""
    print_message("\nNeural Network Analysis Mode")
    print_message("Using AI neural network for enhanced persona prediction.")
    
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
    
    print_message("\nAI: Running neural network analysis...")
    
    try:
        # Use neural network analyzer
        analyzer = NeuralNetworkAnalyzer()
        result = analyzer.analyze_question_neural(question_text)
        
        # Display results
        print_message(f"\n--- Neural Network Analysis ---")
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
        
        # Store analysis
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT INTO perspectives (question_id, persona_name, analysis_text) VALUES (?, ?, ?)",
                       (question_id, result['primary_persona'], result['analysis']))
        conn.commit()
        conn.close()
        
        print_message(f"\nAI: Neural network analysis complete!")
        
        # Ask for feedback
        feedback_choice = input("\nWas this analysis helpful? (y/n/skip): ").strip().lower()
        if feedback_choice in ['y', 'yes']:
            print_message("Thank you! This feedback helps improve the neural network.")
        elif feedback_choice in ['n', 'no']:
            correct_persona = input("What was the correct persona? (Artist/Philosopher/Engineer/Empath): ").strip().title()
            if correct_persona in ['Artist', 'Philosopher', 'Engineer', 'Empath']:
                analyzer.add_training_feedback(question_text, correct_persona)
                print_message(f"Feedback recorded. Neural network will learn from this.")
        
    except Exception as e:
        print_message(f"Neural analysis failed: {e}")
        print_message("Falling back to standard analysis...")
        ask_a_question_flow(username)
