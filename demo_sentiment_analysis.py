from transformers import pipeline

def main():
    classifier = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

    text = "Transformers make modern AI systems powerful and scalable."
    result = classifier(text)

    print("\nInput Text:")
    print(text)
    print("\nPrediction:")
    print(result)

if __name__ == "__main__":
    main()
