import os
from pathlib import Path
from datasets import load_dataset
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template
from trl import SFTConfig, SFTTrainer


def main():
    hf_token = os.environ["HF_TOKEN"]
    hf_repo = os.environ["HF_REPO"]

    model_name = "unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit"
    max_seq_length = 2048
    dataset_path = str(Path(__file__).resolve().parent / "dataset.jsonl")

    # 1. Load 4-bit quantized base model and tokenizer
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    # 2. Attach QLoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    # 3. Load and format dataset with Qwen2.5 chat template
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")
    dataset = load_dataset("json", data_files=dataset_path, split="train")

    def format_prompts(examples):
        texts = []
        for instruction, output in zip(examples["instruction"], examples["output"]):
            messages = [
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": output},
            ]
            texts.append(
                tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            )
        return {"text": texts}

    dataset = dataset.map(format_prompts, batched=True)

    # 4. Fine-tune with SFTTrainer (configured for Colab T4 16GB VRAM)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        dataset_num_proc=2,
        packing=False,
        args=SFTConfig(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            max_steps=60,
            learning_rate=2e-4,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir="outputs",
            report_to="none",
        ),
    )

    trainer.train()

    # 5. Export to q4_k_m GGUF and push to Hugging Face Hub
    model.push_to_hub_gguf(
        hf_repo,
        tokenizer,
        quantization_method="q4_k_m",
        token=hf_token,
    )
    print(f"Successfully pushed q4_k_m GGUF model to https://huggingface.co/{hf_repo}")


if __name__ == "__main__":
    main()
