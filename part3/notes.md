## Get to Work 1
* Leaderboard on llms on sentiment analysis: https://huggingface.co/spaces/btzsc/btzsc-leaderboard
* Try (2) different prompts and compare.
* Try different combination of top_p and temperature, as well as greedy generation.
* Try also different family of llms (We could try also Jev model)

## Get to Work 2
* LoRA, we could also inspect others as well.
* Performance per flop (?)

## Get to Work 3
* Compare with Jev or another family
* Rope for the chosen model family
* Compare with projects 1,2
* Pareto curve check the [medium link](https://cobusgreyling.medium.com/the-pareto-frontier-for-ai-agents-fa477eaaac6e)

## Get to Work 4
* Go Emotions dataset [hugging face](https://huggingface.co/datasets/google-research-datasets/go_emotions)
* Check tutorial for paraphrastic variation
* Not sure about the last bullet.


## Get to Work 5
* Uncertainty quantification error (Conformal prediction).
* Ensemble of models.
* User feedback + investigate at which prompts the model fails.

## Extra mile
* Write the prompt 2 times.
* Chain of thought.


## How to call the .sh files 

sbatch part3/generate-0-shot.sh --emotions --prompt prompt1

sbatch part3/generate-few-shot.sh --emotions --prompt prompt1 --num_examples_per_class 3

sbatch part3/generate-few-shot.sh --prompt prompt2 --num_examples_per_class 2

sbatch part3/generate-few-shot-ood.sh --emotions --num_examples_per_class 2