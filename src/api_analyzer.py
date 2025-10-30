"""
API-based Analyzer for Persona Decision Maker
Uses OpenAI API instead of local neural network
"""

import os
import json
import httpx
from openai import OpenAI
from src.analysis import get_persona_analysis
from src.personas import get_all_personas
from src.small_llm import SmallLLM, build_small_llm_from_personas

class APIAnalyzer:
    """Analyzer using a provider (default: Hugging Face) for enhanced persona prediction"""
    
    def __init__(self, api_key=None):
        # Select provider: 'huggingface' (default) or 'openai'
        self.provider = os.environ.get("LLM_PROVIDER", "huggingface").lower()
        
        if self.provider == "openai":
            # Use provided API key or try to get from environment variable
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
            if not self.api_key:
                raise ValueError(
                    "OpenAI API key is required. Set OPENAI_API_KEY or use LLM_PROVIDER=huggingface with HUGGINGFACE_API_TOKEN."
                )
            # OpenAI client (v1.0.0+)
            http_client = httpx.Client(trust_env=False, timeout=30)
            self.client = OpenAI(api_key=self.api_key, http_client=http_client)
        elif self.provider == "huggingface":
            # Hugging Face Inference API
            self.hf_token = os.environ.get("HUGGINGFACE_API_TOKEN")
            self.hf_model = os.environ.get("HUGGINGFACE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
            if not self.hf_token:
                raise ValueError(
                    "Hugging Face API token is required. Set HUGGINGFACE_API_TOKEN environment variable."
                )
            self.http_client = httpx.Client(trust_env=False, timeout=30)
        else:
            raise ValueError(f"Unsupported LLM_PROVIDER '{self.provider}'. Use 'huggingface' or 'openai'.")
        
        # Get personas for reference
        self.persona_objects = get_all_personas()
        self.personas = [p.name for p in self.persona_objects]

        # Build tiny local LLM fallback from persona descriptions
        self.small_llm = build_small_llm_from_personas(self.persona_objects)
    
    def analyze_question_api(self, question_text):
        """Analyze question using selected provider (default: Hugging Face)"""
        try:
            # Create prompt
            prompt = self._create_analysis_prompt(question_text)
            
            if self.provider == "huggingface":
                # Compose combined prompt for text-generation models
                combined = (
                    f"{prompt['system']}\n\n{prompt['user']}\n\n"
                    "Return JSON exactly as specified."
                )
                headers = {"Authorization": f"Bearer {self.hf_token}"}
                payload = {
                    "inputs": combined,
                    "parameters": {
                        "max_new_tokens": 500,
                        "temperature": 0.3,
                        "return_full_text": False
                    }
                }
                resp = self.http_client.post(
                    f"https://api-inference.huggingface.co/models/{self.hf_model}",
                    headers=headers,
                    json=payload
                )
                resp.raise_for_status()
                data = resp.json()
                # Extract generated text
                if isinstance(data, list) and data and isinstance(data[0], dict) and "generated_text" in data[0]:
                    content = data[0]["generated_text"]
                elif isinstance(data, list) and data and isinstance(data[0], str):
                    content = data[0]
                elif isinstance(data, dict) and "generated_text" in data:
                    content = data["generated_text"]
                else:
                    content = json.dumps(data)
                # Parse JSON content
                try:
                    result = json.loads(content)
                except json.JSONDecodeError:
                    start = content.find("{")
                    end = content.rfind("}")
                    if start != -1 and end != -1 and end > start:
                        try:
                            result = json.loads(content[start:end+1])
                        except Exception:
                            result = {}
                    else:
                        result = {}
                api_result = {
                    'persona': result.get('persona', self.personas[0]),
                    'confidence': float(result.get('confidence', 0.5)),
                    'reason': result.get('reason', 'No reason provided'),
                    'analysis': result.get('analysis', f"Analysis of '{question_text}' not available")
                }
            else:
                # OpenAI API path
                response = self.client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": prompt["system"]},
                        {"role": "user", "content": prompt["user"]}
                    ],
                    temperature=0.3,
                    max_tokens=500
                )
                # Parse API response
                api_result = self._parse_api_response(response, question_text)
            
            # Get traditional analysis for comparison
            traditional_results = self._get_traditional_analysis(question_text)
            best_traditional = max(traditional_results, key=lambda x: x['relevance'])
            
            # Determine final result based on API confidence
            if api_result['confidence'] > 0.7:  # High confidence in API prediction
                primary_persona = api_result['persona']
                confidence = api_result['confidence']
                method = "Hugging Face API" if self.provider == "huggingface" else "OpenAI API"
            else:  # Low confidence, use traditional
                primary_persona = best_traditional['persona']
                confidence = min(best_traditional['relevance'] / 3.0, 1.0)
                method = "Traditional Analysis"
            
            # Get analysis for primary persona
            analysis_text, _ = get_persona_analysis(primary_persona, question_text)
            
            return {
                'primary_persona': primary_persona,
                'confidence': confidence,
                'analysis': api_result['analysis'] if api_result['confidence'] > 0.7 else analysis_text,
                'method': method,
                'api_prediction': (api_result['persona'], api_result['confidence']),
                'traditional_prediction': (best_traditional['persona'], best_traditional['relevance']),
                'all_traditional': traditional_results
            }
            
        except Exception as e:
            print(f"❌ API analysis failed: {e}")
            # Fallback to traditional analysis with small LLM augmentation
            fallback = self._fallback_analysis(question_text)
            try:
                llm_text = self.small_llm.generate(
                    f"{fallback['primary_persona']} perspective: {question_text}",
                    max_tokens=50
                )
                # Prefer existing analysis; append local generation for color
                combined = fallback['analysis'] + "\n\nLocal LLM: " + llm_text
                fallback['analysis'] = combined
                fallback['method'] = fallback.get('method', 'Traditional Fallback') + " + Small LLM"
            except Exception as _:
                # If local generation fails, keep standard fallback
                pass
            return fallback
    
    def _create_analysis_prompt(self, question_text):
        """Create prompt for OpenAI API"""
        system_prompt = f"""You are an expert decision-making assistant that analyzes questions and determines which persona would best answer them.
The available personas are: {', '.join(self.personas)}.

For each persona:
- Artist: Creative, intuitive, focuses on aesthetics, expression, and emotional impact
- Philosopher: Analytical, reflective, focuses on meaning, ethics, and fundamental questions
- Engineer: Practical, systematic, focuses on solutions, efficiency, and technical details
- Empath: Compassionate, understanding, focuses on human needs, relationships, and emotional well-being

Analyze the question and determine:
1. Which persona would provide the most valuable perspective (choose exactly one)
2. A confidence score (0.0-1.0) for your selection
3. A brief analysis explaining why this persona is most suitable
4. A detailed response from the perspective of the chosen persona

Format your response as JSON with the following structure:
{{
  "persona": "Name of the chosen persona",
  "confidence": 0.0-1.0,
  "reason": "Brief explanation for choosing this persona",
  "analysis": "Detailed response from the persona's perspective"
}}"""

        user_prompt = f"Question: {question_text}"
        
        return {
            "system": system_prompt,
            "user": user_prompt
        }
    
    def _parse_api_response(self, response, question_text):
        """Parse OpenAI API response"""
        try:
            # Extract content from response
            content = response.choices[0].message.content
            
            # Parse JSON from content
            result = json.loads(content)
            
            # Validate and return structured result
            return {
                'persona': result.get('persona', self.personas[0]),
                'confidence': float(result.get('confidence', 0.5)),
                'reason': result.get('reason', 'No reason provided'),
                'analysis': result.get('analysis', f"Analysis of '{question_text}' not available")
            }
        except (json.JSONDecodeError, KeyError, AttributeError) as e:
            print(f"Error parsing API response: {e}")
            # Return default values if parsing fails
            return {
                'persona': self.personas[0],
                'confidence': 0.3,
                'reason': 'API response parsing failed',
                'analysis': f"The API response for '{question_text}' could not be parsed correctly."
            }
    
    def _get_traditional_analysis(self, question_text):
        """Get traditional analysis for all personas"""
        traditional_results = []
        
        for persona_name in self.personas:
            analysis_text, relevance_score = get_persona_analysis(persona_name, question_text)
            traditional_results.append({
                'persona': persona_name,
                'relevance': relevance_score,
                'analysis': analysis_text
            })
        
        return traditional_results
    
    def _fallback_analysis(self, question_text):
        """Fallback to traditional analysis"""
        analysis_results = self._get_traditional_analysis(question_text)
        best_result = max(analysis_results, key=lambda x: x['relevance'])
        
        return {
            'primary_persona': best_result['persona'],
            'confidence': min(best_result['relevance'] / 3.0, 1.0),
            'analysis': best_result['analysis'],
            'method': "Traditional Fallback",
            'api_prediction': (None, 0),
            'traditional_prediction': (best_result['persona'], best_result['relevance']),
            'all_traditional': analysis_results
        }
    
    def get_enhanced_conclusion(self, analysis_result):
        """Get enhanced final conclusion using selected provider"""
        try:
            # Create prompt for enhanced conclusion
            prompt = self._create_conclusion_prompt(analysis_result)
            
            if self.provider == "huggingface":
                combined = (
                    f"{prompt['system']}\n\n{prompt['user']}\n\n"
                    "Return JSON exactly as specified."
                )
                headers = {"Authorization": f"Bearer {self.hf_token}"}
                payload = {
                    "inputs": combined,
                    "parameters": {
                        "max_new_tokens": 300,
                        "temperature": 0.3,
                        "return_full_text": False
                    }
                }
                resp = self.http_client.post(
                    f"https://api-inference.huggingface.co/models/{self.hf_model}",
                    headers=headers,
                    json=payload
                )
                resp.raise_for_status()
                data = resp.json()
                # Extract text
                if isinstance(data, list) and data and isinstance(data[0], dict) and "generated_text" in data[0]:
                    content = data[0]["generated_text"]
                elif isinstance(data, list) and data and isinstance(data[0], str):
                    content = data[0]
                elif isinstance(data, dict) and "generated_text" in data:
                    content = data["generated_text"]
                else:
                    content = json.dumps(data)
            else:
                # OpenAI API path
                response = self.client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": prompt["system"]},
                        {"role": "user", "content": prompt["user"]}
                    ],
                    temperature=0.3,
                    max_tokens=300
                )
                content = response.choices[0].message.content
            
            # Parse content as JSON
            try:
                result = json.loads(content)
                return {
                    'message': result.get('message', 'No conclusion available'),
                    'keyInsight': result.get('keyInsight', 'No key insight available'),
                    'proximity': float(result.get('proximity', 75)),
                    'method': 'Hugging Face Enhanced Analysis' if self.provider == 'huggingface' else 'OpenAI Enhanced Analysis'
                }
            except json.JSONDecodeError:
                # If JSON parsing fails, use the raw content
                return {
                    'message': content[:200] + "...",
                    'keyInsight': 'API response parsing failed',
                    'proximity': 60,
                    'method': 'Hugging Face Raw Response' if self.provider == 'huggingface' else 'OpenAI Raw Response'
                }
                
        except Exception as e:
            print(f"❌ Enhanced conclusion failed: {e}")
            # Create a simple fallback conclusion
            return {
                'message': f"Based on the {analysis_result['primary_persona']} perspective, a thoughtful approach is recommended.",
                'keyInsight': "Consider multiple viewpoints",
                'proximity': 60,
                'method': 'Fallback Analysis'
            }
    
    def _create_conclusion_prompt(self, analysis_result):
        """Create prompt for enhanced conclusion"""
        system_prompt = """You are an expert decision-making assistant that synthesizes analysis results into clear, insightful conclusions.
Based on the analysis provided, create a concise, meaningful conclusion that captures the essence of the insight.

Format your response as JSON with the following structure:
{
  "message": "A clear, concise conclusion (2-3 sentences)",
  "keyInsight": "One key takeaway (10 words or less)",
  "proximity": 0-100 (confidence score)
}"""

        user_prompt = f"""Analysis from {analysis_result['primary_persona']} perspective (confidence: {analysis_result['confidence']:.1%}):
{analysis_result['analysis']}"""
        
        return {
            "system": system_prompt,
            "user": user_prompt
        }
    
    def get_recommended_decisions(self, analysis_result, question_text):
        """Return 3 persona-specific recommended actions and a short rationale.
        analysis_result: dict with keys 'primary_persona', 'confidence', 'analysis'
        """
        persona = analysis_result['primary_persona']
        conf = analysis_result['confidence']
        recs = []
        rationale = ""
        if persona in ["Artist", "The Artist"]:
            rationale = "Lean into creative energy while keeping momentum."
            recs = [
                "Schedule a 48-hour creative sprint focused on the decision context",
                "Pick one small artistic deliverable to ship within 7 days",
                "Create a joy ledger: track moments of inspiration daily for 2 weeks"
            ]
        elif persona in ["Philosopher", "The Philosopher"]:
            rationale = "Align actions with core values and long-term meaning."
            recs = [
                "Write a one-page values audit and map options to each value",
                "Draft two future narratives and choose the ethically strongest",
                "Define a decision principle; apply it consistently for one month"
            ]
        elif persona in ["Engineer", "The Engineer"]:
            rationale = "Reduce risk with measurable steps and clear constraints."
            recs = [
                "List top 3 risks; add one mitigation per risk",
                "Define success metrics and a 30-day MVP experiment",
                "Compute runway and set a no-go threshold to prevent overcommitment"
            ]
        elif persona in ["Empath", "The Empath"]:
            rationale = "Prioritize relationships and emotional impact respectfully."
            recs = [
                "Identify stakeholders and plan two honest conversations",
                "Draft a harm-minimization plan for affected parties",
                "Set weekly reflection on emotional impact for the next month"
            ]
        else:
            rationale = "Use a balanced approach combining logic, values, and empathy."
            recs = [
                "Draft pros/cons with ethical notes",
                "Consult one trusted mentor",
                "Commit to a reversible trial step"
            ]
        # Confidence-based modifier
        if conf < 0.5:
            recs.append("Add a second perspective review to balance low confidence")
        return {"rationale": rationale, "recommendations": recs}