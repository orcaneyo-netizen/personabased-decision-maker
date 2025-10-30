"""
Test script for API-based analyzer
"""

import os
import sys
from dotenv import load_dotenv

# Load environment variables from .env file (if it exists)
load_dotenv()

# Import the APIAnalyzer
from src.api_analyzer import APIAnalyzer

def test_api_analyzer():
    """Test the API-based analyzer with a sample question"""
    
    # Check if API key is available
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("⚠️ OPENAI_API_KEY environment variable not found.")
        print("Please set your OpenAI API key using:")
        print("  - Windows: $env:OPENAI_API_KEY='your-api-key'")
        print("  - Or create a .env file with: OPENAI_API_KEY=your-api-key")
        return False
    
    try:
        # Create analyzer
        analyzer = APIAnalyzer()
        
        # Test questions
        test_questions = [
            "What's the best way to design a garden that attracts butterflies?",
            "Is artificial intelligence a threat to humanity?",
            "How can I optimize my home network for better performance?",
            "How do I help my friend who is going through a difficult time?"
        ]
        
        # Run tests
        for question in test_questions:
            print(f"\n\n--- Testing Question: '{question}' ---")
            
            # Get analysis
            result = analyzer.analyze_question_api(question)
            
            # Display results
            print(f"Primary Persona: {result['primary_persona']}")
            print(f"Confidence: {result['confidence']:.1%}")
            print(f"Method: {result['method']}")
            print(f"\nAnalysis Summary: {result['analysis'][:150]}...")
            
            # Get enhanced conclusion
            synthesis = analyzer.get_enhanced_conclusion(result)
            
            print(f"\n--- ENHANCED FINAL VERDICT ---")
            print(f"Message: {synthesis['message']}")
            print(f"Core Insight: {synthesis['keyInsight']}")
            print(f"Confidence Score: {synthesis['proximity']:.0f}%")
            print(f"Method: {synthesis['method']}")
        
        print("\n✅ API Analyzer test completed successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ API Analyzer test failed: {e}")
        return False

if __name__ == "__main__":
    success = test_api_analyzer()
    sys.exit(0 if success else 1)