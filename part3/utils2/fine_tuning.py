import argparse
import random
import pickle
import os
import json
import sys
from pathlib import Path

from datasets import Dataset
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

if __package__:
    from .prompt_catalog import build_instruction, class_letters, DEFAULT_CLASS_NAMES, DEFAULT_TASK_DESCRIPTION
    from .model_names import model_label, model_source
    from .cost_tracking import CostMeter, compare_with_full_fine_tuning, profile_training_flops
else:
    from prompt_catalog import build_instruction, class_letters, DEFAULT_CLASS_NAMES, DEFAULT_TASK_DESCRIPTION
    from model_names import model_label, model_source
    from cost_tracking import CostMeter, compare_with_full_fine_tuning, profile_training_flops

# Direct script execution places utils2, rather than part3, on the import path.
if __package__ and "." in __package__:
    from ..few_shot import sample_examples, format_examples, text_key
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from few_shot import sample_examples, format_examples, text_key


def adapter_fold_dir(output_dir, model_name, fold):
    return os.path.join(output_dir, f"{model_label(model_name)}-fold-{fold}")


class MeteredSFTTrainer(SFTTrainer):
    """SFTTrainer that measures the cost of training, leaving out evaluation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.meter = CostMeter()
        self.examples_seen = 0
        self.padded_tokens_seen = 0

    def training_step(self, model, inputs, *args, **kwargs):
        self.examples_seen += inputs["input_ids"].shape[0]
        self.padded_tokens_seen += inputs["input_ids"].numel()
        return super().training_step(model, inputs, *args, **kwargs)

    def evaluate(self, *args, **kwargs):
        with self.meter.paused():
            return super().evaluate(*args, **kwargs)


class FineTuning:
    def __init__(self, device: str, model_name: str, use_bf16: bool,
                 class_names: list = DEFAULT_CLASS_NAMES, task_description: str = DEFAULT_TASK_DESCRIPTION,
                 instruction=None, answer_format="letter", num_examples_per_class=0, seed=0,
                 train_seed=0, compare_full_flops=False):
        self.device = device
        self.model_name = model_name
        self.use_bf16 = use_bf16
        self.class_names = class_names
        self.answers = class_names if answer_format == "class_name" else class_letters(class_names)
        self.instruction = instruction or build_instruction(class_names, task_description, answer_format=answer_format)
        self.answer_format = answer_format
        self.num_examples_per_class = num_examples_per_class
        self.seed = seed              # chooses the demonstrations, like --seed in generate.py
        self.train_seed = train_seed  # adapter initialisation, data order and dropout
        self.compare_full_flops = compare_full_flops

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
                                report_to: str, eval_steps: int, eval_strategy: str, save_steps: int,
                                max_steps: int = -1, gradient_checkpointing: bool = False):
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
        max_steps=max_steps,
        # TRL turns this on by default. It saves memory but repeats the forward pass, which adds FLOPs.
        gradient_checkpointing=gradient_checkpointing,
        seed=self.train_seed,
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
    
    def _tokenize(self, example):
        """Tokenize one chat so that only the answer counts towards the loss.

        The prompt is built exactly as in generate.py. Its labels are -100, which the loss ignores, so the
        model learns to answer instead of learning to reproduce the instruction and the input text.
        """
        messages = example["messages"]
        # enable_thinking=False matches generate.py for hybrid reasoning models (Qwen3)
        prompt = self.tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        chat = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        if not chat.startswith(prompt) or len(chat) == len(prompt):
            raise ValueError("The chat template formats the training prompt differently from the prompt used for "
                             f"generation.\nGeneration prompt: {prompt!r}\nTraining chat: {chat!r}")
        # The template already contains the special tokens
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = self.tokenizer(chat[len(prompt):], add_special_tokens=False)["input_ids"]
        input_ids = prompt_ids + answer_ids
        # Never truncate: that would cut off the answer, which comes last
        if len(input_ids) > self.context_limit:
            raise ValueError(f"Training prompt exceeds the model context ({self.context_limit} tokens). "
                             "Shorten the prompt or use fewer examples per class.")
        return {"input_ids": input_ids, "labels": [-100] * len(prompt_ids) + answer_ids}

    def _prepare_dataset(self, pairs, instruction):
        dataset = Dataset.from_dict({"messages": [self._create_text_from_example(x, instruction) for x in pairs]})
        return dataset.map(self._tokenize, remove_columns=dataset.column_names)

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

        config = getattr(self.model.config, "text_config", self.model.config)
        self.context_limit = min(self.tokenizer.model_max_length,
                                 getattr(config, "max_position_embeddings", self.tokenizer.model_max_length))
        # Keep the entire chat, including its answer (TRL would otherwise truncate to 1024 tokens)
        self.training_args.max_length = self.context_limit

        # Seed before creating the adapter, because its initial weights are random
        set_seed(self.train_seed)
        self._prepare_peft_model()

        # No data collator: TRL's default one pads our labels. DataCollatorForLanguageModeling
        # would replace them with a copy of input_ids and so undo the masking.
        evaluate = self.training_args.eval_strategy != "no"
        trainer = MeteredSFTTrainer(
            model=self.model, args=self.training_args,
            train_dataset=self._prepare_dataset(training_set, instruction),
            eval_dataset=self._prepare_dataset(validation_set, instruction) if evaluate else None,
            processing_class=self.tokenizer,
        )

        trainer.meter.start()
        trainer.train()
        trainer.meter.stop()

        # Save train/eval losses logged during training
        fold_dir = adapter_fold_dir(output_dir, self.model_name, fold)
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
        meta_data["train_seed"] = self.train_seed
        meta_data["num_training_texts"] = len(training_set)

        with open(f"{fold_dir}/meta_data.json", "w") as f:
            json.dump(meta_data, f, indent=2, default=str)

        self._save_cost(trainer, fold_dir)

    def _save_cost(self, trainer, fold_dir):
        """Save the cost of this fold. The adapter is already saved, so a failed FLOP count loses nothing."""
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        cost = trainer.meter.summary()
        cost.update({
            "steps": trainer.state.global_step,
            "examples": trainer.examples_seen,
            "examples_per_second": trainer.examples_seen / cost["seconds"],
            "padded_tokens": trainer.padded_tokens_seen,
            "trainable_parameters": trainable,
            "total_parameters": sum(p.numel() for p in self.model.parameters()),
            "adapter_bytes": os.path.getsize(f"{fold_dir}/lora-adapter/adapter_model.safetensors"),
            "gradient_checkpointing": self.training_args.gradient_checkpointing,
            "per_device_train_batch_size": self.training_args.per_device_train_batch_size,
        })
        try:
            cost["flops_per_padded_token"] = profile_training_flops(trainer)
            cost["estimated_training_flops"] = cost["flops_per_padded_token"] * trainer.padded_tokens_seen
            if self.compare_full_flops:
                cost["full_fine_tuning_comparison"] = compare_with_full_fine_tuning(trainer)
        except Exception as exc:
            print(f"Could not count FLOPs: {exc!r}")
            cost["flops_error"] = repr(exc)
        with open(f"{fold_dir}/cost.json", "w") as f:
            json.dump(cost, f, indent=2)
        print("Training cost:", json.dumps(cost, indent=2))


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
    args.add_argument("--logging_steps", type=int, default=10)
    args.add_argument("--save_strategy", type=str, default="no",
                      help="Intermediate checkpoints. The final adapter is always saved")
    args.add_argument("--report_to", type=str, default="none")
    args.add_argument("--eval_steps", type=int, default=1000)
    args.add_argument("--eval_strategy", type=str, default="no",
                      help="When to compute the validation loss, e.g. epoch. Only use it on the tuning split")
    args.add_argument("--save_steps", type=int, default=1000)
    args.add_argument("--r", type=int, default=8)
    args.add_argument("--lora_alpha", type=int, help="Default: 2 * r, so the LoRA scaling (alpha / r) stays the same")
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
    args.add_argument("--train_seed", type=int, default=0,
                      help="Seed for the adapter, data order and dropout (--seed only chooses demonstrations)")
    args.add_argument("--max_steps", type=int, default=-1, help="Stop after this many steps, for a short profiling run")
    args.add_argument("--gradient_checkpointing", action="store_true",
                      help="Use less memory, but repeat the forward pass")
    args.add_argument("--compare_full_flops", action="store_true",
                      help="Also count the FLOPs full fine-tuning would need on a small batch")
    args.add_argument("--no_overwrite", action="store_true", help="Stop if an adapter for a requested fold exists")
    args = args.parse_args()
    if args.lora_alpha is None:
        args.lora_alpha = 2 * args.r
    if args.num_examples_per_class < 0:
        raise ValueError("--num_examples_per_class must be nonnegative")

    # Load the cross validation sets
    with open(args.input_path, "rb") as f:
        cross_validation_sets = pickle.load(f)

    # pickle layout: [ {fold: {"training": ..., "validation": ...}, ...} ]
    folds = cross_validation_sets[0] if isinstance(cross_validation_sets, list) else cross_validation_sets
    requested_folds = list(folds) if args.fold is None else [args.fold]

    # Check every fold before loading the model, so that a long job does not fail halfway
    if args.no_overwrite:
        existing = [d for d in (adapter_fold_dir(args.output_dir, args.model_name, fold) for fold in requested_folds)
                    if os.path.isdir(os.path.join(d, "lora-adapter"))]
        if existing:
            raise SystemExit("These adapters already exist. Choose another --run_name:\n" + "\n".join(existing))

    # Create the output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    ft = FineTuning(device=args.device, model_name=args.model_name, use_bf16=args.use_bf16,
                    class_names=args.class_names, task_description=args.task_description,
                    instruction=args.instruction, answer_format=args.answer_format,
                    num_examples_per_class=args.num_examples_per_class, seed=args.seed,
                    train_seed=args.train_seed, compare_full_flops=args.compare_full_flops)

    ft.load_lora_config(r=args.r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, target_modules=args.target_modules, bias=args.bias, task_type=args.task_type)
    ft.load_training_arguments(output_dir=args.output_dir, num_train_epochs=args.num_train_epochs, per_device_train_batch_size=args.per_device_train_batch_size, per_device_eval_batch_size=args.per_device_eval_batch_size, learning_rate=args.learning_rate, logging_steps=args.logging_steps, save_strategy=args.save_strategy, report_to=args.report_to, eval_steps=args.eval_steps, eval_strategy=args.eval_strategy, save_steps=args.save_steps, max_steps=args.max_steps, gradient_checkpointing=args.gradient_checkpointing)

    for fold in requested_folds:
        ft.train(training_set=folds[fold]["training"], validation_set=folds[fold]["validation"],
                 fold=fold, output_dir=args.output_dir)
