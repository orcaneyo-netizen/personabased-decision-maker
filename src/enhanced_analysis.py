"""
Enhanced Analysis System with ML Integration
Integrates trained persona models with existing analysis framework
"""

import os
import json
import pickle
import torch
import numpy as np
from ml_training_system import PersonaModelTrainer
from analysis import get_persona_analysis as original_get_persona_analysis

class EnhancedAnalysisEngine:
    """Enhanced analysis engine using trained ML models"""
    
    def __init__(self):
        self.trainer = PersonaModelTrainer()
        self.models_loaded = False
        self.load_models()
        
        # Enhanced persona configurations
        self.enhanced_personas = {
            'Artist': {
                'description': 'Focuses on creativity, emotions, and personal fulfillment',
                'keywords': ['creative', 'art', 'passion', 'travel', 'adventure', 'quit', 'express', 'inspiration'],
                'analysis_style': 'emotional_and_creative',
                'confidence_threshold': 0.6
            },
            'Philosopher': {
                'description': 'Focuses on ethics, values, and long-term meaning',
                'keywords': ['ethical', 'values', 'purpose', 'meaning', 'should', 'right', 'moral', 'conscience'],
                'analysis_style': 'ethical_and_existential',
                'confidence_threshold': 0.6
            },
            'Engineer': {
                'description': 'Focuses on logic, data, and systematic analysis',
                'keywords': ['data', 'risk', 'financial', 'job', 'career', 'pros', 'cons', 'optimize', 'systematic'],
                'analysis_style': 'logical_and_analytical',
                'confidence_threshold': 0.6
            },
            'Empath': {
                'description': 'Focuses on relationships and emotional impact',
                'keywords': ['family', 'friends', 'relationships', 'well-being', 'conflict', 'loved ones', 'harmony'],
                'analysis_style': 'relational_and_emotional',
                'confidence_threshold': 0.6
            }
        }
    
    def load_models(self):
        """Load trained models"""
        try:
            # Check if models exist
            model_files = [
                os.path.join(self.trainer.model_dir, 'traditional_models.pkl'),
                os.path.join(self.trainer.model_dir, 'neural_model.pth')
            ]
            
            if all(os.path.exists(f) for f in model_files):
                self.models_loaded = True
                print("✅ ML models loaded successfully")
            else:
                print("⚠️  ML models not found. Using fallback analysis.")
                self.models_loaded = False
                
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            self.models_loaded = False
    
    def analyze_question_ml(self, question_text):
        """Analyze question using trained ML models"""
        if not self.models_loaded:
            return self.fallback_analysis(question_text)
        
        try:
            # Get predictions from both models
            neural_persona, neural_conf = self.trainer.predict_persona(question_text, 'neural')
            trad_persona, trad_conf = self.trainer.predict_persona(question_text, 'traditional')
            
            # Ensemble prediction (weighted average)
            persona_scores = {}
            for persona in self.enhanced_personas.keys():
                score = 0
                if neural_persona == persona:
                    score += neural_conf * 0.7  # Neural model gets higher weight
                if trad_persona == persona:
                    score += trad_conf * 0.3
                persona_scores[persona] = score
            
            # Get best prediction
            best_persona = max(persona_scores, key=persona_scores.get)
            best_score = persona_scores[best_persona]
            
            # Check confidence threshold
            if best_score < 0.4:  # Low confidence
                return self.fallback_analysis(question_text)
            
            return {
                'primary_persona': best_persona,
                'confidence': best_score,
                'all_scores': persona_scores,
                'neural_prediction': (neural_persona, neural_conf),
                'traditional_prediction': (trad_persona, trad_conf)
            }
            
        except Exception as e:
            print(f"ML analysis failed: {e}")
            return self.fallback_analysis(question_text)
    
    def fallback_analysis(self, question_text):
        """Fallback to original keyword-based analysis"""
        print("Using fallback analysis (keyword-based)")
        
        # Use original analysis system
        personas = ['Artist', 'Philosopher', 'Engineer', 'Empath']
        results = []
        
        for persona in personas:
            analysis, relevance = original_get_persona_analysis(persona, question_text)
            results.append({
                'persona': persona,
                'relevance': relevance,
                'analysis': analysis
            })
        
        # Find best match
        best_result = max(results, key=lambda x: x['relevance'])
        
        return {
            'primary_persona': best_result['persona'],
            'confidence': min(best_result['relevance'] / 3.0, 1.0),  # Normalize to 0-1
            'all_scores': {r['persona']: r['relevance'] for r in results},
            'fallback_mode': True
        }
    
    def get_enhanced_analysis(self, question_text):
        """Get enhanced analysis combining ML predictions with detailed persona insights"""
        
        # Get ML prediction
        ml_result = self.analyze_question_ml(question_text)
        primary_persona = ml_result['primary_persona']
        confidence = ml_result['confidence']
        
        # Get detailed analysis from original system
        analysis_text, relevance_score = original_get_persona_analysis(primary_persona, question_text)
        
        # Enhance analysis based on confidence and persona style
        enhanced_analysis = self.enhance_analysis_text(
            analysis_text, 
            primary_persona, 
            confidence, 
            question_text
        )
        
        # Get secondary perspectives
        secondary_personas = self.get_secondary_personas(ml_result['all_scores'], primary_persona)
        
        return {
            'primary_persona': primary_persona,
            'confidence': confidence,
            'analysis': enhanced_analysis,
            'relevance_score': relevance_score,
            'secondary_personas': secondary_personas,
            'ml_enabled': self.models_loaded,
            'all_scores': ml_result['all_scores']
        }
    
    def enhance_analysis_text(self, analysis_text, persona, confidence, question_text):
        """Enhance analysis text based on ML confidence and persona style"""
        
        # Add confidence indicator
        confidence_level = "high" if confidence > 0.8 else "medium" if confidence > 0.6 else "low"
        
        enhanced = f"**AI Confidence: {confidence_level.title()} ({confidence:.1%})**\n\n"
        enhanced += analysis_text
        
        # Add persona-specific enhancements
        persona_config = self.enhanced_personas[persona]
        
        if confidence > 0.8:
            enhanced += f"\n\n**{persona} Insight:** This perspective strongly aligns with your question. "
            enhanced += f"The {persona.lower()} approach is particularly relevant here because "
            enhanced += f"your question touches on {persona_config['description'].lower()}."
        
        elif confidence < 0.5:
            enhanced += f"\n\n**⚠️ Mixed Signals:** While {persona} provides one perspective, "
            enhanced += "your question may benefit from multiple viewpoints. Consider exploring "
            enhanced += "other persona perspectives for a more complete analysis."
        
        # Add actionable enhancement
        enhanced += f"\n\n**Next Steps:** Based on the {persona} perspective, consider these immediate actions:"
        
        if persona == 'Artist':
            enhanced += "\n1. Spend 15 minutes visualizing your ideal creative outcome"
            enhanced += "\n2. Identify one small creative action you can take today"
            enhanced += "\n3. Reflect on what truly inspires you about this decision"
        
        elif persona == 'Philosopher':
            enhanced += "\n1. Write down your core values related to this decision"
            enhanced += "\n2. Consider the long-term ethical implications"
            enhanced += "\n3. Ask: 'What would I want to be remembered for?'"
        
        elif persona == 'Engineer':
            enhanced += "\n1. Create a pros/cons list with specific metrics"
            enhanced += "\n2. Identify the key risks and mitigation strategies"
            enhanced += "\n3. Set measurable success criteria for your decision"
        
        elif persona == 'Empath':
            enhanced += "\n1. List all people who will be affected by this decision"
            enhanced += "\n2. Have honest conversations with key stakeholders"
            enhanced += "\n3. Consider how to minimize negative emotional impact"
        
        return enhanced
    
    def get_secondary_personas(self, all_scores, primary_persona):
        """Get secondary persona perspectives"""
        # Sort by score and exclude primary
        sorted_scores = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
        secondary = []
        
        for persona, score in sorted_scores[1:3]:  # Get top 2 secondary
            if score > 0.3:  # Only include if reasonably relevant
                analysis, _ = original_get_persona_analysis(persona, "")
                secondary.append({
                    'persona': persona,
                    'score': score,
                    'brief_insight': self.get_brief_insight(persona, score)
                })
        
        return secondary
    
    def get_brief_insight(self, persona, score):
        """Get brief insight for secondary persona"""
        insights = {
            'Artist': f"Consider the creative and emotional aspects (relevance: {score:.1%})",
            'Philosopher': f"Think about ethical implications and values (relevance: {score:.1%})",
            'Engineer': f"Analyze the logical and systematic approach (relevance: {score:.1%})",
            'Empath': f"Consider relationship and emotional impact (relevance: {score:.1%})"
        }
        return insights.get(persona, f"Additional {persona} perspective (relevance: {score:.1%})")
    
    def get_final_synthesis_enhanced(self, analysis_result):
        """Enhanced final synthesis with ML insights"""
        
        primary_persona = analysis_result['primary_persona']
        confidence = analysis_result['confidence']
        secondary_personas = analysis_result['secondary_personas']
        
        # Base synthesis
        synthesis = {
            'message': f"Based on AI analysis, the **{primary_persona}** perspective is most relevant to your question (confidence: {confidence:.1%}).",
            'proximity': confidence * 100,
            'mostRelevant': primary_persona,
            'keyInsight': self.extract_key_insight(analysis_result['analysis']),
            'ml_enabled': analysis_result['ml_enabled']
        }
        
        # Add secondary insights if available
        if secondary_personas:
            synthesis['secondary_insights'] = [
                f"Also consider {sp['persona']}: {sp['brief_insight']}"
                for sp in secondary_personas
            ]
        
        # Add confidence-based recommendations
        if confidence > 0.8:
            synthesis['recommendation'] = f"High confidence in {primary_persona} approach. Focus primarily on this perspective."
        elif confidence > 0.6:
            synthesis['recommendation'] = f"Moderate confidence in {primary_persona} approach. Consider secondary perspectives as well."
        else:
            synthesis['recommendation'] = "Low confidence - consider multiple perspectives for a balanced view."
        
        return synthesis
    
    def extract_key_insight(self, analysis_text):
        """Extract key insight from analysis text"""
        lines = analysis_text.split('\n')
        for line in lines:
            if '**ADVICE:**' in line:
                return line.replace('**ADVICE:**', '').strip()
        return "Focus on the core perspective provided."

# Integration functions for existing system
def get_enhanced_persona_analysis(persona_name, question_text):
    """Enhanced version of original get_persona_analysis"""
    engine = EnhancedAnalysisEngine()
    result = engine.get_enhanced_analysis(question_text)
    
    if result['primary_persona'] == persona_name:
        return result['analysis'], result['relevance_score']
    else:
        # Return original analysis for non-primary personas
        return original_get_persona_analysis(persona_name, question_text)

def get_enhanced_final_conclusion(analysis_results):
    """Enhanced version of original get_final_conclusion"""
    engine = EnhancedAnalysisEngine()
    
    # Convert analysis_results to enhanced format
    enhanced_result = {
        'primary_persona': analysis_results[0]['persona'] if analysis_results else 'Artist',
        'confidence': 0.7,  # Default confidence
        'analysis': analysis_results[0]['analysis'] if analysis_results else '',
        'relevance_score': analysis_results[0]['relevance'] if analysis_results else 0,
        'secondary_personas': [],
        'ml_enabled': engine.models_loaded,
        'all_scores': {r['persona']: r['relevance'] for r in analysis_results}
    }
    
    return engine.get_final_synthesis_enhanced(enhanced_result)

def main():
    """Test the enhanced analysis system"""
    print("=== Enhanced Analysis System Test ===")
    
    engine = EnhancedAnalysisEngine()
    
    test_questions = [
        "Should I quit my high-paying job to pursue my art?",
        "What's the most ethical way to handle this business decision?",
        "How can I optimize my career path for maximum success?",
        "How will this decision affect my family relationships?"
    ]
    
    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print('='*60)
        
        result = engine.get_enhanced_analysis(question)
        
        print(f"Primary Persona: {result['primary_persona']}")
        print(f"Confidence: {result['confidence']:.1%}")
        print(f"ML Enabled: {result['ml_enabled']}")
        
        print(f"\nAnalysis:\n{result['analysis']}")
        
        if result['secondary_personas']:
            print(f"\nSecondary Perspectives:")
            for sp in result['secondary_personas']:
                print(f"  • {sp['persona']}: {sp['brief_insight']}")
        
        synthesis = engine.get_final_synthesis_enhanced(result)
        print(f"\nFinal Synthesis: {synthesis['message']}")
        print(f"Recommendation: {synthesis['recommendation']}")

if __name__ == "__main__":
    main()
