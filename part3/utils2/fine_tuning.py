import argparse
import random
import pickle
import os
import json
import sys
from pathlib import Path

from datasets import Dataset
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

if __package__:
    from .prompt_catalog import build_instruction, class_letters, DEFAULT_CLASS_NAMES, DEFAULT_TASK_DESCRIPTION
    from .model_names import model_label, model_source
else:
    from prompt_catalog import build_instruction, class_letters, DEFAULT_CLASS_NAMES, DEFAULT_TASK_DESCRIPTION
    from model_names import model_label, model_source

# Direct script execution places utils2, rather than part3, on the import path.
if __package__ and "." in __package__:
    from ..few_shot import sample_examples, format_examples, text_key
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from few_shot import sample_examples, format_examples, text_key


class FineTuning:
    def __init__(self, device: str, model_name: str, use_bf16: bool,
                 class_names: list = DEFAULT_CLASS_NAMES, task_description: str = DEFAULT_TASK_DESCRIPTION,
                 instruction=None, answer_format="letter", num_examples_per_class=0, seed=0):
        self.device = device
        self.model_name = model_name
        self.use_bf16 = use_bf16
        self.class_names = class_names
        self.answers = class_names if answer_format == "class_name" else class_letters(class_names)
        self.instruction = instruction or build_instruction(class_names, task_description, answer_format=answer_format)
        self.answer_format = answer_format
        self.num_examples_per_class = num_examples_per_class
        self.seed = seed
        self.custom_context = bool(instruction or num_examples_per_class)

        self._load_tokenizer_and_model()
    
    def _load_tokenizer_and_model(self):
        # Load the tokenizer and model
        kwargs = {}
        if self.use_bf16 and torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.bfloat16
        
        source = model_source(self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(source, **kwargs)
        self.model.to(self.device)
      
    def load_lora_config(self, r: int, lora_alpha: int, lora_dropout: float, target_modules: list[str], bias: str, task_type: str):
        # Configure LoRA parameters
        model_type = self.model.config.model_type
        if target_modules is None and model_type == "gemma3":
            # Multimodal Gemma 3 (4b/12b/27b): adapt only the language model's attention,
            # not the vision tower (which also has q/k/v_proj layers). PEFT treats a str as a regex.
            target_modules = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)"
        elif target_modules is None and model_type in {"llama", "qwen2", "qwen3", "gemma", "gemma2", "gemma3_text"}:
            # Same attention projections for every family, so LoRA runs are comparable across models
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        self.lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias=bias,
            task_type=task_type,
        )

    def load_training_arguments(self,output_dir: str, num_train_epochs: int, per_device_train_batch_size: int, 
                                per_device_eval_batch_size: int, learning_rate: float, logging_steps: int, save_strategy: str, 
                                report_to: str, eval_steps: int, eval_strategy: str, save_steps: int):
        # Configure training parameters
        self.training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        learning_rate=learning_rate,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        save_strategy=save_strategy,
        save_steps=save_steps,
        logging_steps=logging_steps,
        report_to=report_to, 
        bf16=self.use_bf16, 
        disable_tqdm=False)

    def _prepare_peft_model(self):
        # Load a new LoRA adapter for each fold; unload any previous adapter without merging
        # so base weights stay as the original pretrained model.
        if hasattr(self.model, "unload"):
            self.model = self.model.unload()

        self.model = get_peft_model(self.model, self.lora_config)
        self.model.to(self.device)
        self.model.print_trainable_parameters()

    def _create_text_from_example(self, example, instruction=None):
        topic = self.answers[example[1]]
        instance = f"Input: {example[0]}\nAnswer:"
        datapoint = [{"role": "system", "content": instruction or self.instruction},
                    {"role": "user", "content": instance},
                    {"role": "assistant", "content": topic}]
        
        return datapoint
    
    def _format_chat(self, example):
        # Format the training and validation prompts
        return {
            "text": self.tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,  # match generate.py for hybrid reasoning models (Qwen3)
            )
        }
    
    def _tokenize(self, example):
        # Tokenize without padding; DataCollatorForLanguageModeling pads dynamically per batch
        if self.custom_context:
            tokens = self.tokenizer(example["text"], truncation=False, padding=False)
            if any(len(row) > self.context_limit for row in tokens["input_ids"]):
                raise ValueError(f"Training prompt exceeds the model context ({self.context_limit} tokens). "
                                 "Shorten the prompt or use fewer examples per class.")
            return tokens
        return self.tokenizer(example["text"], truncation=True, max_length=256, padding=False)

    def train(self, training_set: list[dict], validation_set: list[dict], fold: int, output_dir: str):
        instruction = self.instruction
        if self.num_examples_per_class:
            # Reserve the demonstrations as context and keep validation targets out of the pool.
            validation_keys = {text_key(text) for text, _ in validation_set}
            pool = [(text, label) for text, label in training_set if text_key(text) not in validation_keys]
            demos = sample_examples(pool, self.answers, self.num_examples_per_class, random.Random(self.seed), fold)
            instruction = format_examples(instruction, self.answers, demos)
            reserved = {text_key(text) for group in demos for text in group}
            training_set = [(text, label) for text, label in training_set if text_key(text) not in reserved]
            if not training_set:
                raise ValueError(f"Fold {fold}: no training targets remain after reserving the demonstrations.")

        if self.custom_context:
            config = getattr(self.model.config, "text_config", self.model.config)
            self.context_limit = min(self.tokenizer.model_max_length,
                                     getattr(config, "max_position_embeddings", self.tokenizer.model_max_length))
            # TRL renamed max_seq_length to max_length. Keep the entire chat, including its answer.
            if hasattr(self.training_args, "max_length"):
                self.training_args.max_length = self.context_limit
            else:
                self.training_args.max_seq_length = self.context_limit

        self._prepare_peft_model()
        training_set = [self._create_text_from_example(x, instruction) for x in training_set]
        validation_set = [self._create_text_from_example(x, instruction) for x in validation_set]

        training_set = {"messages": training_set}
        validation_set = {"messages": validation_set}

        training_dataset = Dataset.from_dict(training_set)
        validation_dataset = Dataset.from_dict(validation_set)

        training_dataset = training_dataset.map(self._format_chat)
        validation_dataset = validation_dataset.map(self._format_chat)

        tokenized_training_dataset = training_dataset.map(self._tokenize, batched=True, batch_size=16, remove_columns=training_dataset.column_names)
        tokenized_validation_dataset = validation_dataset.map(self._tokenize, batched=True, batch_size=16, remove_columns=validation_dataset.column_names)

        tokenized_training_dataset = tokenized_training_dataset.with_format("torch")
        tokenized_validation_dataset = tokenized_validation_dataset.with_format("torch")

        # Create the data collator
        data_collator = DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm=False)

        # Train the LoRA adapter
        trainer = SFTTrainer(model=self.model, args=self.training_args, train_dataset=tokenized_training_dataset, 
                            eval_dataset=tokenized_validation_dataset, data_collator=data_collator, processing_class=self.tokenizer)

        trainer.train()

        # Save train/eval losses logged during training
        fold_dir = os.path.join(output_dir, f"{model_label(self.model_name)}-fold-{fold}")
        os.makedirs(fold_dir, exist_ok=True)
        with open(f"{fold_dir}/trainer_log_history.json", "w") as f:
            json.dump(trainer.state.log_history, f, indent=2)

        # Save the LoRA adapter
        self.model.save_pretrained(f"{fold_dir}/lora-adapter")
        self.tokenizer.save_pretrained(f"{fold_dir}/lora-adapter")

        #Save meta-data with arguments
        meta_data = {}
        meta_data["train_config"] = self.training_args.to_dict()
        meta_data["lora_config"] = self.lora_config.__dict__
        meta_data["model_name"] = self.model_name
        meta_data["fold"] = fold
        meta_data["class_names"] = self.class_names
        meta_data["instruction"] = instruction
        meta_data["answer_format"] = self.answer_format
        meta_data["num_examples_per_class"] = self.num_examples_per_class

        with open(f"{fold_dir}/meta_data.json", "w") as f:
            json.dump(meta_data, f, indent=2, default=str)

if __name__ == "__main__":
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)

    # Parse arguments
    args = argparse.ArgumentParser()
    args.add_argument("--fold", type=int, default=None)
    args.add_argument("--device", type=str, default="cuda")
    args.add_argument("--model_name", default="qwen-0.5b-instruct",
                      help="Hub ID, local checkpoint directory, or course alias for a decoder-only chat model")
    args.add_argument("--input_path", type=str, default="/home/eilia/nlp1/part3/data/cross_validation_sets.pkl")
    args.add_argument("--use_bf16", action=argparse.BooleanOptionalAction, default=True)
    args.add_argument("--output_dir", type=str, default="/home/eilia/nlp1/part3/lora-models")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--num_train_epochs", type=int, default=1)
    args.add_argument("--per_device_train_batch_size", type=int, default=64)
    args.add_argument("--per_device_eval_batch_size", type=int, default=64)
    args.add_argument("--learning_rate", type=float, default=2e-4)
    args.add_argument("--logging_steps", type=int, default=1000)
    args.add_argument("--save_strategy", type=str, default="epoch")
    args.add_argument("--report_to", type=str, default="none")
    args.add_argument("--eval_steps", type=int, default=1000)
    args.add_argument("--eval_strategy", type=str, default="steps")
    args.add_argument("--save_steps", type=int, default=1000)
    args.add_argument("--r", type=int, default=8)
    args.add_argument("--lora_alpha", type=int, default=16)
    args.add_argument("--lora_dropout", type=float, default=0.05)
    args.add_argument("--target_modules", nargs="+",
                      help="LoRA target modules (default: Q/K/V/O projections for Llama and Qwen2, PEFT defaults otherwise)")
    args.add_argument("--bias", type=str, default="none")
    args.add_argument("--task_type", type=str, default="CAUSAL_LM")
    # Class names in label-id order (id 0 -> first name). Default: AG News.
    args.add_argument("--class_names", nargs="+", default=DEFAULT_CLASS_NAMES)
    args.add_argument("--task_description", type=str, default=DEFAULT_TASK_DESCRIPTION)
    args.add_argument("--instruction", help="System instruction before any demonstrations")
    args.add_argument("--answer_format", choices=("letter", "class_name"), default="letter")
    args.add_argument("--num_examples_per_class", type=int, default=0)
    args = args.parse_args()
    if args.num_examples_per_class < 0:
        raise ValueError("--num_examples_per_class must be nonnegative")

    random.seed(args.seed)

    # Create the output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    ft = FineTuning(device=args.device, model_name=args.model_name, use_bf16=args.use_bf16,
                    class_names=args.class_names, task_description=args.task_description,
                    instruction=args.instruction, answer_format=args.answer_format,
                    num_examples_per_class=args.num_examples_per_class, seed=args.seed)

    ft.load_lora_config(r=args.r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, target_modules=args.target_modules, bias=args.bias, task_type=args.task_type)
    ft.load_training_arguments(output_dir=args.output_dir, num_train_epochs=args.num_train_epochs, per_device_train_batch_size=args.per_device_train_batch_size, per_device_eval_batch_size=args.per_device_eval_batch_size, learning_rate=args.learning_rate, logging_steps=args.logging_steps, save_strategy=args.save_strategy, report_to=args.report_to, eval_steps=args.eval_steps, eval_strategy=args.eval_strategy, save_steps=args.save_steps)

    
    # Load the cross validation sets
    with open(args.input_path, "rb") as f:
        cross_validation_sets = pickle.load(f)

    # pickle layout: [ {fold: {"training": ..., "validation": ...}, ...} ]
    folds = cross_validation_sets[0] if isinstance(cross_validation_sets, list) else cross_validation_sets

    def training_set_from_cross_validation_sets(folds: dict, fold: int, output_dir: str):
        training_set = folds[fold]["training"]
        validation_set = folds[fold]["validation"]

        ft.train(training_set=training_set, validation_set=validation_set, fold=fold, output_dir=output_dir)

    if args.fold is not None:
        training_set_from_cross_validation_sets(folds=folds, fold=args.fold, output_dir=args.output_dir)
    else:
        for fold in folds.keys():
            training_set_from_cross_validation_sets(folds=folds, fold=fold, output_dir=args.output_dir)
