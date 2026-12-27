from .gemini import generate

CLASSES = [
    "Troubleshooting System Configuration",
    "Troubleshooting Model Preparation",
    "Troubleshooting Control and Instrumentation",
    "Troubleshooting Performance Optimization",
    "More Troubleshooting: Simulink Real-Time Support",
]


def classify_troubleshooting_category(query):
    category = generate(f"Return exactly one of {CLASSES} for this issue: {query}")[
        "answer"
    ]
    if category not in CLASSES:
        raise ValueError("Unknown troubleshooting category")
    return category


def category_to_faiss_key(category):
    return "faiss_" + category.lower().replace(":", "").replace("-", "").replace(
        " ", "_"
    )
