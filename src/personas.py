class Persona:
    def __init__(self, name, description, perspective):
        self.name = name
        self.description = description
        self.perspective = perspective

def get_all_personas():
    """Returns a list of the four predefined persona archetypes."""
    return [
        Persona(
            "The Artist",
            "Focuses on creativity, emotions, and personal fulfillment.",
            "Considers the emotional landscape and the path that sparks joy and creativity."
        ),
        Persona(
            "The Empath",
            "Focuses on relationships, emotional impact, and well-being of others.",
            "Analyzes the decision's impact on your relationships and the people you care about."
        ),
        Persona(
            "The Philosopher",
            "Focuses on ethics, long-term purpose, and personal values.",
            "Explores the ethical and existential implications of the choice for your long-term happiness."
        ),
        Persona(
            "The Engineer",
            "Focuses on logic, data, and risk-benefit analysis.",
            "Breaks down the problem into a logical flow of risks, rewards, and quantifiable metrics."
        )
    ]