import re
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib
import numpy as np

# --- 1. TRAINING DATA (Simulated Dataset) ---
# 100 question/persona pairs to train the classification model.
TRAINING_DATA = [
    # Engineer (Practicality, Risk, Finance, System) - 25 examples
    ("What is the **Financial Risk** of starting a new **Career**?", "The Engineer"),
    ("Should I take a high-**Risk** investment opportunity?", "The Engineer"),
    ("What are the **Pros and Cons** of moving for a higher **Salary**?", "The Engineer"),
    ("How do I **Quantify** the success rate of this new **Job**?", "The Engineer"),
    ("I need a **Systematic** approach to quitting my **Job**.", "The Engineer"),
    ("What is my projected **Financial** runway for the next six months?", "The Engineer"),
    ("How much **Data** do I need before I can make a decision?", "The Engineer"),
    ("I need a **Logical** breakdown of this complex **Problem**.", "The Engineer"),
    ("What is the **Cost** of delaying this **Project**?", "The Engineer"),
    ("Should I buy or rent based on **Current Market Data**?", "The Engineer"),
    ("What are the **Measurable** objectives for this life change?", "The Engineer"),
    ("I need a **Risk** assessment for purchasing a large asset.", "The Engineer"),
    ("How do I **Systematically** eliminate bad choices?", "The Engineer"),
    ("How will my **Taxes** be affected by this new **Income** stream?", "The Engineer"),
    ("What is the **ROI** (Return on Investment) on going back to school?", "The Engineer"),
    ("Can I create a **Contingency Plan** for a worst-case scenario?", "The Engineer"),
    ("How do I **Optimize** my current **Resource** allocation?", "The Engineer"),
    ("I need **Hard Data** to convince my partners of this plan.", "The Engineer"),
    ("Should I **Automate** my small business tasks?", "The Engineer"),
    ("What is the **Safest** path to retirement?", "The Engineer"),
    ("What are the **Budget** implications of this **Lifestyle** change?", "The Engineer"),
    ("How do I **De-risk** this potentially volatile **Venture**?", "The Engineer"),
    ("What are the **Legal** **Implications** of this career move?", "The Engineer"),
    ("How do I **Benchmark** my current success against the industry standard?", "The Engineer"),
    ("I need a **Flowchart** for making large **Purchases**.", "The Engineer"),

    # Artist (Fulfillment, Emotion, Creativity, Passion) - 25 examples
    ("Should I quit my **Job** to pursue my **Passion** for **Art**?", "The Artist"),
    ("How can I find **Joy** and **Creative** inspiration in my daily routine?", "The Artist"),
    ("I feel stuck; how can I find a sense of **Adventure**?", "The Artist"),
    ("Does this **Decision** align with my inner **Child**?", "The Artist"),
    ("What will truly **Fulfill** my **Soul**?", "The Artist"),
    ("I need to escape my routine and find **Inspiration**.", "The Artist"),
    ("How do I **Balance** security with **Artistic Freedom**?", "The Artist"),
    ("Is it time to completely **Change** my **Aesthetic**?", "The Artist"),
    ("What is the most **Expressive** option available to me?", "The Artist"),
    ("I need a **Creative** outlet; should I go **Part-time**?", "The Artist"),
    ("How do I embrace **Chaos** and **Uncertainty** in my life?", "The Artist"),
    ("Where can I **Travel** to spark my next great **Idea**?", "The Artist"),
    ("I feel **Drained**; how do I **Refill** my **Emotional** tank?", "The Artist"),
    ("How can I make my **Work** feel more **Meaningful** and less corporate?", "The Artist"),
    ("Should I prioritize **Experience** over **Income** right now?", "The Artist"),
    ("How can I turn my **Hobby** into a **Viable** source of joy?", "The Artist"),
    ("What new **Medium** should I explore to feel **Excited** again?", "The Artist"),
    ("How do I overcome this **Creative Block** I'm facing?", "The Artist"),
    ("Which choice offers the most opportunities for **Spontaneous** living?", "The Artist"),
    ("Is my current environment **Stimulating** enough for my **Art**?", "The Artist"),
    ("How do I foster deeper **Self-expression**?", "The Artist"),
    ("I need a dramatic **Shift** to feel **Alive** again.", "The Artist"),
    ("What decision maximizes my **Personal Growth**?", "The Artist"),
    ("Should I embrace the **Risk** for the sake of **Inspiration**?", "The Artist"),
    ("Where do I find my **Muse**?", "The Artist"),

    # Empath (Relationships, Emotion, Connection, Conflict) - 25 examples
    ("My **Family** is against my **Career** move. How should I proceed?", "The Empath"),
    ("How do I handle **Conflict** with a difficult **Colleague**?", "The Empath"),
    ("Is this **Decision** going to damage my **Relationship** with my **Spouse**?", "The Empath"),
    ("How can I improve my **Emotional** intelligence?", "The Empath"),
    ("How do I set **Boundaries** without hurting **Loved Ones**?", "The Empath"),
    ("I feel **Guilty** about prioritizing myself. What should I do?", "The Empath"),
    ("How can I better **Support** my **Friends** during their tough time?", "The Empath"),
    ("What are the **Emotional** costs of moving away from my **Family**?", "The Empath"),
    ("How can I resolve this **Long-standing** **Argument**?", "The Empath"),
    ("I need advice on **Forgiveness**.", "The Empath"),
    ("How do I foster deeper **Connection** in my community?", "The Empath"),
    ("What is the most **Compassionate** way to deliver bad news?", "The Empath"),
    ("How can I minimize the **Disruption** to my **Children's** lives?", "The Empath"),
    ("I need advice on **Active Listening**.", "The Empath"),
    ("How do I stop taking things **Personally**?", "The Empath"),
    ("What is the most **Nurturing** choice for my current **Situation**?", "The Empath"),
    ("How do I handle a friend who is **Gaining** more success than me?", "The Empath"),
    ("Should I put my **Parents'** needs before my own **Wants**?", "The Empath"),
    ("How do I cope with the **Grief** of a major loss?", "The Empath"),
    ("How can I make sure my **Partner** feels **Heard**?", "The Empath"),
    ("How do I approach a sensitive **Topic** with my **Boss**?", "The Empath"),
    ("What's the best way to mend a broken **Relationship**?", "The Empath"),
    ("How can I foster **Trust** in a new **Team**?", "The Empath"),
    ("I feel **Overwhelmed** by others' expectations. What should I do?", "The Empath"),
    ("How do I create a more **Harmonious** home environment?", "The Empath"),

    # Philosopher (Meaning, Purpose, Values, Ethics, Legacy) - 25 examples
    ("What is the **Meaning** of my life's **Purpose**?", "The Philosopher"),
    ("Is it **Ethical** to prioritize my ambition over my community?", "The Philosopher"),
    ("How do I define my personal **Values** and make decisions based on them?", "The Philosopher"),
    ("What kind of **Legacy** do I want to leave behind?", "The Philosopher"),
    ("How should I reconcile my **Actions** with my **Beliefs**?", "The Philosopher"),
    ("Is there a **Higher Purpose** to my **Suffering**?", "The Philosopher"),
    ("How do I live an **Authentic** life?", "The Philosopher"),
    ("What are the **Moral** **Implications** of my career choice?", "The Philosopher"),
    ("When **Should** I stop pursuing a lost cause?", "The Philosopher"),
    ("How do I measure true **Success** beyond **Money**?", "The Philosopher"),
    ("What is the **Nature** of **Happiness**?", "The Philosopher"),
    ("How do I handle the **Existential Dread** of a major **Change**?", "The Philosopher"),
    ("What is my responsibility to **Society**?", "The Philosopher"),
    ("How do I ensure my **Decision** aligns with my **Integrity**?", "The Philosopher"),
    ("Is it possible to find **Absolute Truth**?", "The Philosopher"),
    ("What does it mean to live a **Good Life**?", "The Philosopher"),
    ("How can I develop stronger **Inner Strength**?", "The Philosopher"),
    ("What **Virtue** am I currently **Neglecting**?", "The Philosopher"),
    ("How do I prepare for **Mortality**?", "The Philosopher"),
    ("Is **Wealth** inherently **Immoral**?", "The Philosopher"),
    ("What principles **Govern** my personal life?", "The Philosopher"),
    ("How can I be **Present** in the moment?", "The Philosopher"),
    ("How do I maintain **Hope** in difficult times?", "The Philosopher"),
    ("What **Beliefs** are holding me back from my potential?", "The Philosopher"),
    ("What is the **Difference** between wants and needs?", "The Philosopher"),
]

# --- 2. MODEL AND TRAINING LOGIC ---

# Initialize global variables for the model
model = None
vectorizer = None

def train_model():
    """Trains the NLP model using the structured data."""
    global model, vectorizer
    
    questions = [item[0] for item in TRAINING_DATA]
    labels = [item[1] for item in TRAINING_DATA]
    
    # 1. Initialize TF-IDF Vectorizer (Converts text to numerical features)
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
    X = vectorizer.fit_transform(questions)
    
    # 2. Train Multinomial Naive Bayes Classifier
    model = MultinomialNB()
    model.fit(X, labels)
    
    print("\n--- AI Model Training Complete (100 Samples) ---")
    
    # NOTE: In a real environment, you would use joblib.dump(model, 'model.pkl') 
    # to save the trained model to avoid retraining on every run.


def predict_persona(question_text):
    """Uses the trained model to predict the most relevant persona."""
    global model, vectorizer
    
    if model is None or vectorizer is None:
        train_model()
        
    # Transform the new question using the fitted vectorizer
    X_new = vectorizer.transform([question_text])
    
    # Predict the persona
    predicted_persona = model.predict(X_new)[0]
    
    # Get probability/confidence scores (used for Proximity Score)
    probabilities = model.predict_proba(X_new)[0]
    classes = model.classes_
    
    # Find the confidence score for the predicted persona
    confidence = probabilities[np.where(classes == predicted_persona)[0][0]]
    
    return predicted_persona, confidence

# --- 3. SOLUTION GENERATION (Using Predicted Persona) ---

def generate_solution_advice(persona_name):
    """
    Returns the full, actionable advice string based on the predicted persona.
    In the final ML version, we only need the predicted name.
    """
    
    if persona_name == "The Artist":
        advice = "**FOCUS:** Prioritize self-expression and joy, choosing soul over security."
        advice += "\n**ADVICE:** View the path as a narrative: choose the chapter you'll be most proud to read later."
        advice += "\n**ACTION:** Dedicate the next 48 hours to living out the emotions of the decision (Option A vs. Option B). Document which feels richer."
    elif persona_name == "The Empath":
        advice = "**FOCUS:** Emotional stability and connection. The decision must minimize lasting damage to your support network."
        advice += "\n**ADVICE:** Emotional honesty precedes structural change. Seek clear communication, not assumption, with those affected."
        advice += "\n**ACTION:** Implement a 'Listening Session.' Dedicate 30 minutes to hearing the perspective of the most affected person without interruption."
    elif persona_name == "The Philosopher":
        advice = "**FOCUS:** Tests the integrity of your personal values. The solution must align your actions with your existential goals."
        advice += "\n**ADVICE:** Do not sacrifice long-term meaning for short-term gain. Conduct a **'Values Audit.'**"
        advice += "\n**ACTION:** Write your own obituary based on both possible outcomes. Which version makes you feel your life was lived fully and ethically? Choose that path."
    elif persona_name == "The Engineer":
        advice = "**FOCUS:** Systematic failure analysis and resource allocation to minimize loss."
        advice += "\n**ADVICE:** Treat this as a minimum viable product (MVP). Dedicate resources to de-risking the first 90 days."
        advice += "\n**ACTION:** Calculate your exact 'Financial Runway' (Time until bankruptcy). If the runway is less than 6 months, the answer is NO."
    else:
        advice = "**FOCUS:** Prediction Error. **ADVICE:** The model was unable to classify your question effectively. **ACTION:** Rephrase your question to be more specific to one core area (e.g., 'risk' or 'purpose')."

    return advice

def get_final_conclusion(analysis_results):
    """
    In the ML version, this function aggregates the single predicted result.
    
    analysis_results should only contain ONE entry for the predicted persona.
    """
    if not analysis_results:
        return {
            'message': "Error: No analysis result found.",
            'proximity': 0,
            'mostRelevant': 'N/A',
            'keyInsight': 'No analysis.'
        }
        
    most_relevant = analysis_results[0]
    
    # Extract Action for keyInsight
    insightLines = most_relevant['analysis'].split('\n')
    keyInsight = 'No specific action defined.' # Default fallback

    if len(insightLines) > 2 and insightLines[2].strip().startswith('**ACTION:**'):
         keyInsight = insightLines[2].replace('**ACTION:** ', '').strip()

    return {
        'message': f"Based on machine learning classification, the most relevant approach for your problem is led by **{most_relevant['persona']}**.",
        'proximity': most_relevant['relevance'] * 100, # Relevance is now the model's confidence score
        'mostRelevant': most_relevant['persona'],
        'keyInsight': keyInsight
    }


def get_persona_analysis(persona_name, question_text):
    """
    Wrapper function for compatibility. In the ML version, this function 
    is called sequentially only to display the chosen persona's result.
    """
    predicted_persona, confidence = predict_persona(question_text)
    
    # Only return analysis if the persona matches the prediction
    if persona_name == predicted_persona:
        analysis_text = generate_solution_advice(persona_name)
        return analysis_text, confidence
    else:
        # Return empty data for non-predicted personas
        return "", 0
