from .gemini import generate


def isQueryRelevantAgent(query):
    answer = generate(
        "Is the current question about MATLAB or Simulink, including syntax and follow-ups? Reply yes or no.\n"
        + query
    )
    return answer["answer"].strip(" *.\n").lower() == "yes"
