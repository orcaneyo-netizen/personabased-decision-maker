"""
Core System Test - No ML Dependencies Required
Tests the basic functionality of the Persona Decision Maker
"""

import os
import sys
from database import setup_database, authenticate_user, create_user, get_db_connection
from personas import get_all_personas
from analysis import get_persona_analysis, get_final_conclusion

def is_valid_question(text):
    """Simple question validation (copied from main.py)"""
    if not text or not text.strip():
        return False, "Your question cannot be empty."
    import re
    safe_chars = re.sub(r'[^a-zA-Z0-9\s.,?!]', '', text)
    if len(safe_chars) / len(text) < 0.5:
        return False, "Your question contains too many unusual symbols or appears to be junk. Please use proper language."
    return True, ""

def test_core_system():
    """Test the core system functionality"""
    print("🧪 Core System Test")
    print("=" * 40)
    
    # Test 1: Database
    print("1. Testing Database...")
    try:
        setup_database()
        print("   ✅ Database initialized")
        
        # Test user operations
        create_user("testuser", "testpass")
        auth_result = authenticate_user("testuser", "testpass")
        if auth_result:
            print("   ✅ User authentication works")
        else:
            print("   ❌ User authentication failed")
            return False
    except Exception as e:
        print(f"   ❌ Database error: {e}")
        return False
    
    # Test 2: Personas
    print("2. Testing Personas...")
    try:
        personas = get_all_personas()
        print(f"   ✅ Found {len(personas)} personas")
        for persona in personas:
            print(f"      • {persona.name}")
    except Exception as e:
        print(f"   ❌ Persona error: {e}")
        return False
    
    # Test 3: Analysis
    print("3. Testing Analysis...")
    try:
        test_question = "Should I quit my job to pursue my art?"
        personas = get_all_personas()
        analysis_results = []
        
        for persona in personas:
            analysis_text, relevance_score = get_persona_analysis(persona.name, test_question)
            analysis_results.append({
                'persona': persona.name,
                'relevance': relevance_score,
                'analysis': analysis_text
            })
        
        final_conclusion = get_final_conclusion(analysis_results)
        print(f"   ✅ Analysis complete - Most relevant: {final_conclusion['mostRelevant']}")
    except Exception as e:
        print(f"   ❌ Analysis error: {e}")
        return False
    
    # Test 4: Question Validation
    print("4. Testing Question Validation...")
    try:
        # Valid question
        valid, error = is_valid_question("Should I quit my job?")
        if not valid:
            print(f"   ❌ Valid question rejected: {error}")
            return False
        
        # Invalid question
        valid, error = is_valid_question("")
        if valid:
            print("   ❌ Empty question accepted")
            return False
        
        print("   ✅ Question validation works")
    except Exception as e:
        print(f"   ❌ Validation error: {e}")
        return False
    
    print("\n🎉 All core tests passed!")
    return True

def demo_analysis():
    """Demo the analysis system"""
    print("\n🎯 Analysis Demo")
    print("=" * 30)
    
    demo_questions = [
        "Should I quit my high-paying job to pursue my art?",
        "Is it ethical to accept this job offer?",
        "How can I optimize my career path?",
        "How will this decision affect my family?"
    ]
    
    for i, question in enumerate(demo_questions, 1):
        print(f"\n{i}. Question: {question}")
        print("-" * 40)
        
        try:
            personas = get_all_personas()
            analysis_results = []
            
            for persona in personas:
                analysis_text, relevance_score = get_persona_analysis(persona.name, question)
                analysis_results.append({
                    'persona': persona.name,
                    'relevance': relevance_score,
                    'analysis': analysis_text
                })
            
            final_conclusion = get_final_conclusion(analysis_results)
            
            print(f"Most relevant persona: {final_conclusion['mostRelevant']}")
            print(f"Confidence: {final_conclusion['proximity']:.0f}%")
            print(f"Key insight: {final_conclusion['keyInsight']}")
            
        except Exception as e:
            print(f"Analysis failed: {e}")

if __name__ == "__main__":
    print("🚀 Persona Decision Maker - Core System Test")
    print("=" * 50)
    
    if test_core_system():
        print("\n✅ Core system is working perfectly!")
        print("\nYou can now:")
        print("1. Run 'python main.py' to start the full application")
        print("2. Login with 'admin' / '1234' or create a new account")
        print("3. Ask decision questions and get multi-perspective analysis")
        
        # Show a quick demo
        demo_analysis()
        
    else:
        print("\n❌ Core system has issues. Please check the errors above.")
    
    print("\n" + "=" * 50)
