from .gemini import generate


def InitialAnsweringAgent(query):
    return generate(
        "You are a MATLAB assistant. Respond briefly and steer unrelated requests back to MATLAB.\n"
        + query
    )
