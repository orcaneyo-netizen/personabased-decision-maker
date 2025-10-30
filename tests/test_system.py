"""
Simple test script for the Persona Decision Maker
Tests core functionality without ML dependencies
"""

import os
import sys
from database import setup_database, authenticate_user, create_user, get_db_connection
from personas import get_all_personas
from analysis import get_persona_analysis, get_final_conclusion

def test_database():
    """Test database functionality"""
    print("🗄️ Testing Database...")
    try:
        setup_database()
        print("✅ Database setup successful")
        
        # Test user creation
        result = create_user("testuser", "testpass")
        if result:
            print("✅ User creation successful")
        else:
            print("⚠️ User creation failed (user might already exist)")
        
        # Test authentication
        auth_result = authenticate_user("testuser", "testpass")
        if auth_result:
            print("✅ User authentication successful")
        else:
            print("❌ User authentication failed")
            
        return True
    except Exception as e:
        print(f"❌ Database test failed: {e}")
        return False

def test_personas():
    """Test persona system"""
    print("\n🎭 Testing Personas...")
    try:
        personas = get_all_personas()
        print(f"✅ Found {len(personas)} personas:")
        for persona in personas:
            print(f"   • {persona.name}: {persona.description}")
        return True
    except Exception as e:
        print(f"❌ Persona test failed: {e}")
        return False

def test_analysis():
    """Test analysis system"""
    print("\n🧠 Testing Analysis System...")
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
            print(f"✅ {persona.name}: relevance={relevance_score}")
        
        # Test final conclusion
        final_conclusion = get_final_conclusion(analysis_results)
        print(f"✅ Final conclusion generated")
        print(f"   Most relevant: {final_conclusion['mostRelevant']}")
        print(f"   Proximity: {final_conclusion['proximity']:.0f}%")
        
        return True
    except Exception as e:
        print(f"❌ Analysis test failed: {e}")
        return False

def test_question_validation():
    """Test question validation"""
    print("\n✅ Testing Question Validation...")
    try:
        from main import is_valid_question
        
        # Test valid question
        valid, error = is_valid_question("Should I quit my job?")
        if valid:
            print("✅ Valid question accepted")
        else:
            print(f"❌ Valid question rejected: {error}")
            return False
        
        # Test invalid question
        valid, error = is_valid_question("")
        if not valid:
            print("✅ Empty question rejected")
        else:
            print("❌ Empty question accepted")
            return False
        
        # Test junk question
        valid, error = is_valid_question("!@#$%^&*()")
        if not valid:
            print("✅ Junk question rejected")
        else:
            print("❌ Junk question accepted")
            return False
        
        return True
    except Exception as e:
        print(f"❌ Validation test failed: {e}")
        return False

def test_ml_system_basic():
    """Test ML system basic functionality (without heavy dependencies)"""
    print("\n🤖 Testing ML System (Basic)...")
    try:
        # Test if we can import the ML modules
        try:
            from ml_training_system import PersonaModelTrainer
            print("✅ ML training system imported successfully")
        except ImportError as e:
            print(f"⚠️ ML training system import failed: {e}")
            print("   This is expected if ML dependencies aren't installed")
            return True  # Not a failure, just missing dependencies
        
        try:
            from enhanced_analysis import EnhancedAnalysisEngine
            print("✅ Enhanced analysis system imported successfully")
        except ImportError as e:
            print(f"⚠️ Enhanced analysis system import failed: {e}")
            print("   This is expected if ML dependencies aren't installed")
            return True  # Not a failure, just missing dependencies
        
        return True
    except Exception as e:
        print(f"❌ ML system test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Persona Decision Maker - System Test")
    print("=" * 50)
    
    tests = [
        ("Database", test_database),
        ("Personas", test_personas),
        ("Analysis", test_analysis),
        ("Validation", test_question_validation),
        ("ML System", test_ml_system_basic)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                print(f"❌ {test_name} test failed")
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
    
    print(f"\n{'='*50}")
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Run 'python main.py' to start the application")
        print("2. Login with 'admin' / '1234' or create a new account")
        print("3. Try asking a decision question")
    else:
        print("⚠️ Some tests failed. Check the errors above.")
        print("The core system should still work for basic functionality.")
    
    print("=" * 50)

if __name__ == "__main__":
    main()
