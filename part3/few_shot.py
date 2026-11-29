import random


def text_key(text):
    return " ".join(text.split()).casefold()


def sample_examples(training, answers, count, rng, fold):
    """Choose count examples per label, using each distinct text at most once."""
    pools = [{} for _ in answers]
    for text, label in training:
        key = text_key(text)
        pools[label].setdefault(key, text)

    for answer, pool in zip(answers, pools):
        if len(pool) < count:
            raise ValueError(
                f"Fold {fold}, label {answer}: requested {count} examples, "
                f"but only {len(pool)} distinct training texts are available."
            )
    remaining = [list(pool) for pool in pools]
    owners = {}

    def claim_text(label, visited):
        visited.add(label)
        choices = remaining[label]
        while choices:
            # Draw without replacement without shuffling the entire training set.
            index = rng.randrange(len(choices))
            key = choices[index]
            choices[index] = choices[-1]
            choices.pop()
            if key not in owners:
                owners[key] = label
                return True

        # A text can have multiple labels. Move its current owner to another
        # example if that is the only way to fill this label's quota.
        for key in pools[label]:
            owner = owners[key]
            if owner not in visited and claim_text(owner, visited):
                owners[key] = label
                return True
        return False

    for label in range(len(answers)):
        for _ in range(count):
            if not claim_text(label, set()):
                raise ValueError(
                    f"Fold {fold}: cannot select {count} examples per label "
                    "without repeating training texts shared across labels."
                )

    selected = [[] for _ in answers]
    for key, label in owners.items():
        selected[label].append(pools[label][key])
    return selected


def format_examples(instruction, answers, selected):
    lines = [instruction, "Here are some examples of inputs and outputs:"]
    for answer, texts in zip(answers, selected):
        lines.extend(f"Input: {text}\nAnswer: {answer}" for text in texts)
    return "\n".join(lines) + "\n"


def build_fold_instructions(folds, instruction, answers, count, seed):
    if count < 1:
        raise ValueError("--num_examples_per_class must be a positive integer")
    rng = random.Random(seed)
    instructions = {}
    for fold, data in folds.items():
        selected = sample_examples(data["training"], answers, count, rng, fold)
        instructions[fold] = format_examples(instruction, answers, selected)
    return instructions
