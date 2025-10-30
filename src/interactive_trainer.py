"""
Interactive Model Training Interface
Integrates with existing persona system for continuous learning
"""

import os
import json
import time
from datetime import datetime
from ml_training_system import PersonaModelTrainer
from database import get_db_connection
import sqlite3

class InteractiveTrainer:
    """Interactive interface for training and improving persona models"""
    
    def __init__(self):
        self.trainer = PersonaModelTrainer()
        self.training_session_active = False
        self.current_question = None
        self.current_predictions = {}
        
    def start_training_session(self):
        """Start an interactive training session"""
        print("\n" + "="*60)
        print("🎯 INTERACTIVE PERSONA MODEL TRAINING")
        print("="*60)
        print("This session will help improve the AI's understanding")
        print("of which persona perspective is most relevant for different questions.")
        print("\nCommands:")
        print("  'train' - Start training with a new question")
        print("  'feedback' - Provide feedback on recent predictions")
        print("  'retrain' - Retrain models with current data")
        print("  'stats' - Show training statistics")
        print("  'quit' - Exit training session")
        print("="*60)
        
        self.training_session_active = True
        
        while self.training_session_active:
            command = input("\nTraining> ").strip().lower()
            
            if command == 'train':
                self.interactive_training()
            elif command == 'feedback':
                self.collect_feedback()
            elif command == 'retrain':
                self.retrain_models()
            elif command == 'stats':
                self.show_training_stats()
            elif command == 'quit':
                self.training_session_active = False
                print("Training session ended. Models saved.")
            else:
                print("Unknown command. Try 'train', 'feedback', 'retrain', 'stats', or 'quit'")
    
    def interactive_training(self):
        """Interactive training with a new question"""
        print("\n--- NEW TRAINING QUESTION ---")
        question = input("Enter a decision question: ").strip()
        
        if not question:
            print("Please enter a valid question.")
            return
        
        self.current_question = question
        
        # Get predictions from all models
        print("\n🤖 AI Analysis:")
        print("-" * 40)
        
        # Traditional model prediction
        try:
            trad_persona, trad_conf = self.trainer.predict_persona(question, 'traditional')
            print(f"Traditional Model: {trad_persona} (confidence: {trad_conf:.3f})")
            self.current_predictions['traditional'] = (trad_persona, trad_conf)
        except Exception as e:
            print(f"Traditional Model: Error - {e}")
            self.current_predictions['traditional'] = (None, 0)
        
        # Neural model prediction
        try:
            neural_persona, neural_conf = self.trainer.predict_persona(question, 'neural')
            print(f"Neural Model: {neural_persona} (confidence: {neural_conf:.3f})")
            self.current_predictions['neural'] = (neural_persona, neural_conf)
        except Exception as e:
            print(f"Neural Model: Error - {e}")
            self.current_predictions['neural'] = (None, 0)
        
        # Show persona descriptions
        print("\n📋 Persona Descriptions:")
        print("-" * 40)
        personas = {
            'Artist': 'Focuses on creativity, emotions, and personal fulfillment',
            'Philosopher': 'Focuses on ethics, values, and long-term meaning',
            'Engineer': 'Focuses on logic, data, and systematic analysis',
            'Empath': 'Focuses on relationships and emotional impact'
        }
        
        for persona, desc in personas.items():
            print(f"• {persona}: {desc}")
        
        # Get user feedback
        print(f"\n❓ Which persona perspective is MOST relevant for: '{question}'?")
        print("Options: Artist, Philosopher, Engineer, Empath, or 'skip'")
        
        user_choice = input("Your choice: ").strip().title()
        
        if user_choice.lower() == 'skip':
            print("Skipped this training example.")
            return
        
        if user_choice not in personas:
            print("Invalid choice. Skipped.")
            return
        
        # Collect additional feedback
        print(f"\n📊 Additional Feedback for '{user_choice}' perspective:")
        relevance_score = self.get_relevance_score()
        
        # Add to training data
        self.trainer.add_user_feedback(question, None, user_choice, relevance_score)
        
        # Show learning impact
        print(f"\n✅ Training data updated!")
        print(f"Question: {question[:50]}...")
        print(f"Correct Persona: {user_choice}")
        print(f"Relevance Score: {relevance_score:.2f}")
        
        # Store in database for persistence
        self.save_training_example(question, user_choice, relevance_score)
    
    def get_relevance_score(self):
        """Get relevance score from user"""
        while True:
            try:
                score = float(input("Relevance score (0.0-1.0, where 1.0 = perfect match): "))
                if 0.0 <= score <= 1.0:
                    return score
                else:
                    print("Please enter a score between 0.0 and 1.0")
            except ValueError:
                print("Please enter a valid number")
    
    def collect_feedback(self):
        """Collect feedback on recent predictions"""
        print("\n--- FEEDBACK COLLECTION ---")
        
        if not self.current_question:
            print("No recent question to provide feedback on.")
            print("Use 'train' command to start with a new question.")
            return
        
        print(f"Recent question: {self.current_question}")
        print("\nCurrent AI predictions:")
        for model_type, (persona, conf) in self.current_predictions.items():
            if persona:
                print(f"  {model_type.title()}: {persona} ({conf:.3f})")
        
        print("\nWas the AI correct? (y/n/skip)")
        feedback = input("Feedback: ").strip().lower()
        
        if feedback == 'skip':
            return
        elif feedback in ['y', 'yes']:
            # AI was correct, reinforce the prediction
            best_model = max(self.current_predictions.items(), key=lambda x: x[1][1])
            best_persona = best_model[1][0]
            self.trainer.add_user_feedback(self.current_question, None, best_persona, 0.9)
            print("✅ Positive feedback recorded!")
        elif feedback in ['n', 'no']:
            # AI was wrong, get correct answer
            print("What was the correct persona perspective?")
            correct_persona = input("Correct persona: ").strip().title()
            if correct_persona in ['Artist', 'Philosopher', 'Engineer', 'Empath']:
                self.trainer.add_user_feedback(self.current_question, None, correct_persona, 0.8)
                print(f"✅ Corrected to {correct_persona}")
            else:
                print("Invalid persona. Feedback not recorded.")
    
    def retrain_models(self):
        """Retrain models with current data"""
        print("\n🔄 Retraining models with updated data...")
        
        # Check if we have enough data
        if len(self.trainer.training_data['questions']) < 50:
            print("⚠️  Not enough training data. Need at least 50 examples.")
            print(f"Current: {len(self.trainer.training_data['questions'])} examples")
            return
        
        try:
            # Retrain traditional models
            print("Training traditional models...")
            self.trainer.train_traditional_models()
            
            # Retrain neural model
            print("Training neural network...")
            self.trainer.train_neural_model()
            
            print("✅ Models retrained successfully!")
            
            # Test with a few examples
            self.test_retrained_models()
            
        except Exception as e:
            print(f"❌ Training failed: {e}")
    
    def test_retrained_models(self):
        """Test retrained models with sample questions"""
        print("\n🧪 Testing retrained models...")
        
        test_questions = [
            "Should I quit my job to pursue my passion?",
            "What's the most ethical way to handle this?",
            "How can I optimize this decision?",
            "How will this affect my family?"
        ]
        
        for question in test_questions:
            print(f"\nQ: {question}")
            try:
                persona, conf = self.trainer.predict_persona(question)
                print(f"A: {persona} (confidence: {conf:.3f})")
            except Exception as e:
                print(f"A: Error - {e}")
    
    def show_training_stats(self):
        """Show training statistics"""
        print("\n📊 TRAINING STATISTICS")
        print("=" * 40)
        
        data = self.trainer.training_data
        total_examples = len(data['questions'])
        
        print(f"Total training examples: {total_examples}")
        
        # Count by persona
        persona_counts = {}
        for label in data['persona_labels']:
            persona = self.trainer.id_to_persona[label]
            persona_counts[persona] = persona_counts.get(persona, 0) + 1
        
        print("\nExamples by persona:")
        for persona, count in persona_counts.items():
            percentage = (count / total_examples) * 100
            print(f"  {persona}: {count} ({percentage:.1f}%)")
        
        # Average relevance scores
        avg_relevance = sum(data['relevance_scores']) / len(data['relevance_scores'])
        print(f"\nAverage relevance score: {avg_relevance:.3f}")
        
        # Feedback distribution
        feedback_counts = {}
        for feedback in data['user_feedback']:
            feedback_counts[feedback] = feedback_counts.get(feedback, 0) + 1
        
        print("\nUser feedback distribution:")
        for feedback, count in feedback_counts.items():
            percentage = (count / total_examples) * 100
            print(f"  {feedback}: {count} ({percentage:.1f}%)")
        
        # Model files status
        print("\nModel files:")
        model_files = [
            'traditional_models.pkl',
            'neural_model.pth',
            'training_data.json'
        ]
        
        for file in model_files:
            file_path = os.path.join(self.trainer.model_dir, file)
            if os.path.exists(file_path):
                size = os.path.getsize(file_path)
                print(f"  ✅ {file} ({size:,} bytes)")
            else:
                print(f"  ❌ {file} (not found)")
    
    def save_training_example(self, question, persona, relevance_score):
        """Save training example to database"""
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            
            # Create training examples table if it doesn't exist
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS training_examples (
                    id INTEGER PRIMARY KEY,
                    question_text TEXT NOT NULL,
                    correct_persona TEXT NOT NULL,
                    relevance_score REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    user_feedback TEXT DEFAULT 'positive'
                )
            ''')
            
            # Insert training example
            cursor.execute('''
                INSERT INTO training_examples 
                (question_text, correct_persona, relevance_score, timestamp, user_feedback)
                VALUES (?, ?, ?, ?, ?)
            ''', (question, persona, relevance_score, str(datetime.now()), 'positive'))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            print(f"Warning: Could not save to database: {e}")
    
    def load_training_examples_from_db(self):
        """Load training examples from database"""
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS training_examples (
                    id INTEGER PRIMARY KEY,
                    question_text TEXT NOT NULL,
                    correct_persona TEXT NOT NULL,
                    relevance_score REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    user_feedback TEXT DEFAULT 'positive'
                )
            ''')
            
            cursor.execute('SELECT question_text, correct_persona, relevance_score FROM training_examples')
            examples = cursor.fetchall()
            
            for question, persona, score in examples:
                persona_id = self.trainer.persona_to_id.get(persona, -1)
                if persona_id >= 0:
                    self.trainer.training_data['questions'].append(question)
                    self.trainer.training_data['persona_labels'].append(persona_id)
                    self.trainer.training_data['relevance_scores'].append(score)
                    self.trainer.training_data['user_feedback'].append('positive')
            
            conn.close()
            print(f"Loaded {len(examples)} training examples from database")
            
        except Exception as e:
            print(f"Could not load from database: {e}")

def main():
    """Main function for interactive training"""
    trainer = InteractiveTrainer()
    
    # Load existing training data
    trainer.trainer.load_training_data()
    trainer.load_training_examples_from_db()
    
    # Start interactive session
    trainer.start_training_session()

if __name__ == "__main__":
    main()
