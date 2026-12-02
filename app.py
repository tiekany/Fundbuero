from transformers import pipeline

@st.cache_resource
def load_ai_model():
    return pipeline(
        "zero-shot-image-classification",
        model="openai/clip-vit-base-patch32",
        device=-1
    )

def predict_image(image):

    classifier = load_ai_model()

    labels = [
        "a photo of a backpack",
        "a photo of a water bottle",
        "a photo of a jacket",
        "a photo of a sweater",
        "a photo of a pencil case",
        "a photo of a lunch box",
        "a photo of a pair of shoes",
        "a photo of headphones",
        "a photo of a school book"
    ]

    predictions = classifier(
        image,
        candidate_labels=labels
    )

    return [
        {
            "label": result["label"],
            "confidence": result["score"]
        }
        for result in predictions
    ]

