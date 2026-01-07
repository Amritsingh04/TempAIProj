from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    model_name = "gpt2"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    prompt = "Open-source AI is transforming the world because"

    inputs = tokenizer(prompt, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=0.7
    )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("\nPrompt:")
    print(prompt)
    print("\nGenerated Output:")
    print(result)

if __name__ == "__main__":
    main()
