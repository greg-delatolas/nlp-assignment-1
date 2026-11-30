# Import relevant packages
import torch
import pickle
import argparse
import os
import json
import sys
from pathlib import Path
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import PeftModel
from tqdm import tqdm

if __package__:
    from .prompt_catalog import DEFAULT_CLASS_NAMES, DEFAULT_TASK_DESCRIPTION, build_instruction, class_letters
    from .model_names import LEGACY_LORA_NAME, model_label, model_source, prediction_label
    from .cost_tracking import CostMeter
else:
    from prompt_catalog import DEFAULT_CLASS_NAMES, DEFAULT_TASK_DESCRIPTION, build_instruction, class_letters
    from model_names import LEGACY_LORA_NAME, model_label, model_source, prediction_label
    from cost_tracking import CostMeter

class Generation:
    def __init__(self, model_name: str, device: str, 
                max_new_tokens: int = 300, use_bf16: bool = True, adapter_path: str = None):
        
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.adapter_path = adapter_path
        self.tokenizer, self.model = self._load_tokenizer_and_model(
            model_name, use_bf16=use_bf16 and self.device == "cuda", adapter_path=adapter_path
        )
        self.model.eval()
        self.reset_usage()

    def reset_usage(self):
        # Totals over all generate calls. The padded and generated counts include padding.
        self.usage = {"prompt_tokens": 0, "padded_prompt_tokens": 0, "generated_tokens": 0}

    def _count_usage(self, input_ids, attention_mask, outputs):
        self.usage["prompt_tokens"] += int(attention_mask.sum())
        self.usage["padded_prompt_tokens"] += input_ids.numel()
        self.usage["generated_tokens"] += outputs.shape[0] * (outputs.shape[1] - input_ids.shape[1])

    def _load_tokenizer_and_model(self, model_name: str, use_bf16: bool, adapter_path: str):
        kwargs = {}
        if use_bf16 and torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.bfloat16
        
        if model_name == LEGACY_LORA_NAME and adapter_path is None:
            raise ValueError(f"{LEGACY_LORA_NAME} requires an adapter path")
        source = model_source(model_name)
        tokenizer = AutoTokenizer.from_pretrained(adapter_path or source)
        model = AutoModelForCausalLM.from_pretrained(source, **kwargs)
        if adapter_path is not None:
            model = PeftModel.from_pretrained(model, adapter_path)

        # Left-padding is required for correct batched generation with decoder-only LMs
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        
        model.to(self.device)
        return tokenizer, model

    def _prompt_ids(self, question: str, instruction: str) -> list:
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": f"Input: {question}\nAnswer:"},
        ]
        # enable_thinking=False makes hybrid reasoning models (e.g. Qwen/Qwen3-4B) answer directly
        # instead of starting with a <think> block; templates without that switch ignore it.
        t = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=False,
            enable_thinking=False,
        )
        if isinstance(t, torch.Tensor):
            t = t.tolist()
        if isinstance(t, dict):
            t = t["input_ids"]
        # apply_chat_template may return a nested batch of size 1
        if len(t) > 0 and isinstance(t[0], list):
            t = t[0]
        return t

    def _inputs(self, question: str, instruction: str) -> torch.Tensor:
        return torch.tensor([self._prompt_ids(question, instruction)], device=self.device)

    def _batch_inputs(self, questions: list, instruction: str):
        input_ids_list = [self._prompt_ids(q, instruction) for q in questions]
        padded = self.tokenizer.pad(
            {"input_ids": input_ids_list},
            padding=True,
            return_tensors="pt",
        )
        return (
            padded["input_ids"].to(self.device),
            padded["attention_mask"].to(self.device),
        )

    def _gen_kw(self, max_new_tokens=None):
        return {
            "max_new_tokens": max_new_tokens or self.max_new_tokens,
            "num_beams": 1,
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": True,
        }

    def _decode_new_tokens(self, outputs: torch.Tensor, input_len: int):
        generated_tokens = outputs[:, input_len:]
        generated_strings = self.tokenizer.batch_decode(
            generated_tokens, skip_special_tokens=True
        )
        return generated_tokens, generated_strings

    def generate_greedy(self, question: str, instruction: str):
        generated_tokens, generated_strings = self.generate_greedy_batch(
            [question], instruction
        )
        return generated_tokens, generated_strings[0]

    def generate_greedy_batch(self, questions: list, instruction: str, max_new_tokens: int = None):
        input_ids, attention_mask = self._batch_inputs(questions, instruction)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                temperature=0.0,
                top_k=0,
                **self._gen_kw(max_new_tokens),
            )
        self._count_usage(input_ids, attention_mask, outputs)
        return self._decode_new_tokens(outputs, input_ids.shape[-1])

    def generate_samples(self, question: str, instruction: str, num_return_sequences: int = 1, seed: int = 42, 
                         temperature: float = 1.0, top_p: float = 1.0):
        generated_tokens, generated_strings = self.generate_samples_batch(
            [question],
            instruction,
            num_return_sequences=num_return_sequences,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
        )
        return generated_tokens, generated_strings

    def generate_samples_batch(
        self,
        questions: list,
        instruction: str,
        num_return_sequences: int = 1,
        seed: int | None = 42,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_new_tokens: int = None,
        top_k: int | None = None,
    ):
        # seed=None continues the current random stream, so batches do not reuse the same draws
        if seed is not None:
            set_seed(seed)
        # top_k=None keeps the model's own default; 0 turns top-k filtering off
        top_k_kw = {} if top_k is None else {"top_k": top_k}

        input_ids, attention_mask = self._batch_inputs(questions, instruction)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=num_return_sequences,
                **top_k_kw,
                **self._gen_kw(max_new_tokens),
            )

        self._count_usage(input_ids, attention_mask, outputs)
        generated_tokens, generated_strings = self._decode_new_tokens(
            outputs, input_ids.shape[-1]
        )
        # Flatten to one string per prompt when num_return_sequences == 1
        if num_return_sequences == 1:
            return generated_tokens, generated_strings

        # Group strings per prompt: [s0_r0, s0_r1, ..., s1_r0, ...]
        grouped = []
        for i in range(len(questions)):
            start = i * num_return_sequences
            grouped.append(generated_strings[start : start + num_return_sequences])
        return generated_tokens, grouped

def parse_generated_string(generated_string: str, class_names: list = DEFAULT_CLASS_NAMES,
                           answer_format: str = "letter") -> int:
    # Drop any reasoning block; an unclosed one (cut off by max_new_tokens) leaves nothing to parse,
    # so stray capitals inside the reasoning are never mistaken for an option letter.
    generated_string = re.sub(r"<think>.*?(</think>|$)", "", generated_string, flags=re.S)
    if answer_format == "class_name":
        # Also strip markdown emphasis/code marks: Gemma often answers "**Joy**"
        answer = generated_string.strip().strip("*_`").strip().removesuffix(".").strip().strip("\"'*_`").strip().casefold()
        return next((i for i, name in enumerate(class_names) if answer == name.casefold()), -1)

    letters = class_letters(class_names)
    # First standalone option letter, e.g. "B", "(B)", "B) Sports"
    match = re.search(rf"\b([{letters[0]}-{letters[-1]}])\b", generated_string)
    if match:
        return letters.index(match.group(1))
    # Fallback: the model answered with the class name instead of the letter
    lowered = generated_string.lower()
    for i, name in enumerate(class_names):
        if name.lower() in lowered:
            return i
    return -1


def answer_token_budget(tokenizer, answers: list, margin: int = 2) -> int:
    """Smallest max_new_tokens that fits every expected answer in its common surface forms.

    answers are the letters (A, B, ...) or the class names (joy, surprise, ...). The variants cover
    capitalisation, "(A)" and a trailing period; margin leaves room for whitespace/EOS tokens.
    """
    variants = []
    for a in answers:
        for v in (a, a.lower(), a.capitalize(), a.upper()):
            variants += [v, f" {v}", f"({v})", f"{v}.", f"**{v}**"]
    longest = max(len(tokenizer(v, add_special_tokens=False)["input_ids"]) for v in variants)
    return max(4, longest + margin)


if __name__ == "__main__":
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--instruction_type", type=str, default="0-shot", choices=["0-shot", "few-shot"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model_name", default="qwen-0.5b-instruct",
                        help="Hub ID, local checkpoint directory, or course alias for a decoder-only chat model")
    parser.add_argument("--input_path", type=str, default="/home/eilia/nlp1/part3/data/cross_validation_sets.pkl")
    parser.add_argument("--output_path", type=str, default="/home/eilia/nlp1/part3/predictions")
    parser.add_argument("--paraphrase_training_path", help="Original CV folds for evaluating flat paraphrase pairs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--adapter_path", help="Fine-tuning output directory containing the per-fold adapters")
    parser.add_argument("--adapter_folds", type=int, nargs="+",
                        help="Evaluate the adapters of these folds on the same data (for single-fold test and OOD files). "
                             "Each adapter gets its own predictions file")
    parser.add_argument("--num_examples_per_class", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Starting batch size; halved automatically on CUDA out-of-memory")
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="First-pass token budget. Default: just enough for the longest letter/class name")
    parser.add_argument("--retry_max_new_tokens", type=int, default=32,
                        help="Budget for the sampling retries of unparseable answers (rare, so it can be larger)")
    parser.add_argument("--temperature", type=float, default=None,
                        help="Sample the answers (and any retries) at this temperature. Default: greedy first pass")
    # Class names in label-id order (id 0 -> first name). Default: AG News.
    parser.add_argument("--class_names", nargs="+", default=DEFAULT_CLASS_NAMES)
    parser.add_argument("--task_description", type=str, default=DEFAULT_TASK_DESCRIPTION)
    parser.add_argument("--instruction", help="Full system instruction, before any few-shot examples")
    parser.add_argument("--answer_format", choices=("letter", "class_name"), default="letter")
    args = parser.parse_args()
    if args.model_name == LEGACY_LORA_NAME and args.adapter_path is None:
        parser.error(f"--adapter_path is required for {LEGACY_LORA_NAME}")
    if args.temperature is not None and not 0 < args.temperature < float("inf"):
        parser.error("--temperature must be a positive number; omit it for greedy decoding")
    if args.adapter_folds and args.adapter_path is None:
        parser.error("--adapter_folds requires --adapter_path")

    # Load cross validation sets
    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)
    
    # Paraphrase pickles contain flat (text, label) pairs. CV pickles contain fold dictionaries.
    if args.paraphrase_training_path or not sets or not isinstance(sets[0], dict):
        fold = args.fold if args.fold is not None else int(Path(args.input_path).parent.name)
        data = {"validation": sets}
        if args.instruction_type == "few-shot":
            if not args.paraphrase_training_path:
                parser.error("Few-shot paraphrase evaluation requires --paraphrase_training_path")
            with open(args.paraphrase_training_path, "rb") as f:
                data["training"] = pickle.load(f)[0][fold]["training"]
        folds = {fold: data}
    else:
        folds = sets[0]

    base_label = model_label(args.model_name)
    output_label = prediction_label(args.model_name, use_adapter=args.adapter_path is not None)

    instruction = args.instruction or build_instruction(
        args.class_names, args.task_description, answer_format=args.answer_format
    )
    if args.instruction_type == "few-shot":
        # Support direct execution from either utils directory.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from few_shot import build_fold_instructions

        answers = args.class_names if args.answer_format == "class_name" else class_letters(args.class_names)
        examples_folds = build_fold_instructions(
            folds, instruction, answers, args.num_examples_per_class, args.seed
        )
        print(examples_folds)

    os.makedirs(args.output_path, exist_ok=True)

    answers = args.class_names if args.answer_format == "class_name" else class_letters(args.class_names)
    # Shared across folds: once a batch size has run out of memory, later folds start lower.
    batch_state = {"size": args.batch_size}

    def run_in_batches(sentences, idxs, generate_fn, desc):
        """Run generate_fn over sentences[idxs] in batches and return {idx: generated_string}.

        Sentences are sorted by length so each batch pads to a similar length (less wasted compute),
        longest first so an out-of-memory error shows up in the first batch. On CUDA OOM the batch
        size is halved and the batch is retried. Results are keyed by the original index.
        """
        order = sorted(idxs, key=lambda i: len(sentences[i]), reverse=True)
        results = {}
        start = 0
        with tqdm(total=len(order), desc=desc) as pbar:
            while start < len(order):
                batch_idxs = order[start : start + batch_state["size"]]
                try:
                    _, strings = generate_fn([sentences[i] for i in batch_idxs])
                except torch.cuda.OutOfMemoryError:
                    if batch_state["size"] == 1:
                        raise
                    torch.cuda.empty_cache()
                    batch_state["size"] = max(1, batch_state["size"] // 2)
                    print(f"CUDA out of memory: retrying with batch size {batch_state['size']}")
                    continue
                results.update(zip(batch_idxs, strings))
                start += len(batch_idxs)
                pbar.update(len(batch_idxs))
        return results

    def generate_predictions(gen, data, save_data_dict, fold: int, instruction: str, seed: int):
        data = list(data)
        n = len(data)
        sentences = [s for s, _ in data]
        max_new_tokens = args.max_new_tokens or answer_token_budget(gen.tokenizer, answers)
        num_retries = 0
        gen.reset_usage()
        meter = CostMeter()
        meter.start()
        decoding = "greedy" if args.temperature is None else f"temperature {args.temperature:g}"
        print(f"fold {fold}: {decoding}, batch size {batch_state['size']}, max_new_tokens {max_new_tokens} "
              f"(retries: {args.retry_max_new_tokens})")
        # Temperature runs seed once per fold and pass, not per batch (see generate_samples_batch)
        fold_seed = seed + 1000 * int(fold)

        def sample_at_temperature(batch, token_budget):
            # top_p=1 and top_k=0 turn both filters off, so only the temperature changes
            return gen.generate_samples_batch(
                batch, instruction, seed=None, temperature=args.temperature,
                top_p=1.0, top_k=0, max_new_tokens=token_budget,
            )

        # Pass 1: greedy or temperature sampling, with a budget just large enough for the answer
        if args.temperature is None:
            def first_pass_fn(batch):
                return gen.generate_greedy_batch(batch, instruction, max_new_tokens=max_new_tokens)
        else:
            set_seed(fold_seed)

            def first_pass_fn(batch):
                return sample_at_temperature(batch, max_new_tokens)

        first_pass = run_in_batches(sentences, range(n), first_pass_fn, desc=f"fold {fold} {decoding}")
        # Keep the original order: paraphrase analysis looks predictions up by index
        save_data_dict[fold] = {}
        for i in range(n):
            first_label = parse_generated_string(first_pass[i], args.class_names, args.answer_format)
            save_data_dict[fold][i] = {
                "sentence": sentences[i],
                "generated_string": first_pass[i],
                "predicted_label": first_label,
                # Retries may replace the two fields above, but never these two
                "first_pass_string": first_pass[i],
                "first_pass_label": first_label,
                "label": data[i][1],
            }
        n_first_failed = sum(v["first_pass_label"] == -1 for v in save_data_dict[fold].values())
        print(f"fold {fold}: {n_first_failed}/{n} predictions unparseable on the first pass")

        # Pass 2: batched sampling retries for invalid predictions
        for try_count in range(3):
            failed_idxs = [i for i in range(n) if save_data_dict[fold][i]["predicted_label"] == -1]
            if not failed_idxs:
                break
            num_retries += len(failed_idxs)
            retry_budget = max(args.retry_max_new_tokens, max_new_tokens)
            if args.temperature is None:
                def retry_fn(batch, retry_seed=seed + try_count, token_budget=retry_budget):
                    return gen.generate_samples_batch(
                        batch, instruction, seed=retry_seed, max_new_tokens=token_budget,
                    )
            else:
                set_seed(fold_seed + try_count + 1)

                def retry_fn(batch, token_budget=retry_budget):
                    return sample_at_temperature(batch, token_budget)

            retried = run_in_batches(
                sentences, failed_idxs, retry_fn, desc=f"fold {fold} retry {try_count + 1}",
            )
            for i, generated_string in retried.items():
                save_data_dict[fold][i]["generated_string"] = generated_string
                save_data_dict[fold][i]["predicted_label"] = parse_generated_string(
                    generated_string, args.class_names, args.answer_format
                )

        meter.stop()

        n_failed = sum(v["predicted_label"] == -1 for v in save_data_dict[fold].values())
        print(f"fold {fold}: {n_failed}/{n} predictions still unparseable after retries")

        #Save the predictions for fold
        output_file = os.path.join(args.output_path, f"{output_label}_{args.instruction_type}_{fold}.json")
        with open(output_file, "w") as f:
            # JSON keys must be strings
            json.dump({str(k): v for k, v in save_data_dict[fold].items()}, f, indent=4)
        print(f"Saved predictions to {output_file}")

        # The "cost_" prefix keeps this file out of evaluate_predictions and the notebook's file patterns
        cost = {
            **meter.summary(), **gen.usage,
            "examples": n, "retries": num_retries,
            "seconds_per_1000_texts": 1000 * meter.seconds / n if n else None,
            "final_batch_size": batch_state["size"],
        }
        cost_file = os.path.join(args.output_path, f"cost_{output_label}_{args.instruction_type}_{fold}.json")
        with open(cost_file, "w") as f:
            json.dump(cost, f, indent=2)
        print(f"Saved inference cost to {cost_file}")

    predictions = {}

    def resolve_adapter_path(fold):
        if args.adapter_path is None:
            return None
        return os.path.join(args.adapter_path, f"{base_label}-fold-{fold}", "lora-adapter")

    def free_generation(gen):
        # Drop model/tokenizer refs so the next fold can load without OOM.
        if gen is None:
            return
        del gen.model
        del gen.tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.fold is not None:
        folds = {args.fold: folds[args.fold]}
    # (fold used for the adapter and file name, fold of the data)
    runs = [(fold, fold) for fold in folds]
    if args.adapter_folds:
        if len(folds) != 1:
            parser.error("--adapter_folds needs data with a single fold, such as test_set.pkl or ood_set.pkl")
        data_fold = next(iter(folds))
        runs = [(adapter_fold, data_fold) for adapter_fold in args.adapter_folds]
    if args.adapter_path is not None:
        # Check every adapter first: PEFT would look for a missing folder on the Hugging Face Hub
        missing = [path for path in (resolve_adapter_path(fold) for fold, _ in runs) if not os.path.isdir(path)]
        if missing:
            raise SystemExit("Adapter not found:\n" + "\n".join(missing))

    gen = None
    for fold, data_fold in tqdm(runs):
        if gen is None or args.adapter_path is not None:
            free_generation(gen)
            gen = Generation(args.model_name, device=args.device, adapter_path=resolve_adapter_path(fold))
        fold_instruction = examples_folds[data_fold] if args.instruction_type == "few-shot" else instruction
        generate_predictions(gen, folds[data_fold]["validation"], predictions, fold, fold_instruction, seed=args.seed)
    free_generation(gen)
