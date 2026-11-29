import random


def sample_examples(training, letters, count, rng, fold):
    """Choose count examples per label, using each distinct text at most once."""
    pools = [{} for _ in letters]
    for text, label in training:
        key = " ".join(text.split()).casefold()
        pools[label].setdefault(key, text)

    for letter, pool in zip(letters, pools):
        if len(pool) < count:
            raise ValueError(
                f"Fold {fold}, label {letter}: requested {count} examples, "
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

    for label in range(len(letters)):
        for _ in range(count):
            if not claim_text(label, set()):
                raise ValueError(
                    f"Fold {fold}: cannot select {count} examples per label "
                    "without repeating training texts shared across labels."
                )

    selected = [[] for _ in letters]
    for key, label in owners.items():
        selected[label].append(pools[label][key])
    return selected


def build_fold_instructions(folds, instruction, letters, count, seed):
    if count < 1:
        raise ValueError("--num_examples_per_class must be a positive integer")
    rng = random.Random(seed)
    instructions = {}
    for fold, data in folds.items():
        selected = sample_examples(data["training"], letters, count, rng, fold)
        lines = [instruction, "Here are some examples of inputs and outputs:"]
        for letter, texts in zip(letters, selected):
            lines.extend(f"Input: {text}\nAnswer: {letter}" for text in texts)
        instructions[fold] = "\n".join(lines) + "\n"
    return instructions
