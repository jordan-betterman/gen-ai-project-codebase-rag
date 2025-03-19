import os

from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    model_id = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

    model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir="./models")
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir="./models")


if __name__ == "__main__":
    main()
