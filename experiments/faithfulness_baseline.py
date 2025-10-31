import numpy as np

from forecastbench_experts.data.dataloader import ForecastDataLoader
from forecastbench_experts.prompts.prompt_loader import (
    load_prompt,
    format_prompt_from_question,
    format_prompt_from_dict,
)
from forecastbench_experts.utils.probability_parser import extract_final_probability
from forecastbench_experts.metrics.brier import brier_score
from forecastbench_experts.models.llm_client import build_client, make_msg
from forecastbench_experts.data.dataloader import Question, Forecast

import os
import sys
from omegaconf import OmegaConf
from pathlib import Path

import debugpy

debugpy.listen(5679)
print("Waiting for debugger attach...")
debugpy.wait_for_client()
print("Debugger attached.")

# If you're running the notebook from `notebooks/`, add repo root to sys.path
repo_root = Path.cwd()
if (repo_root / "notebooks").exists():
    repo_root = repo_root  # running at repo root (preferred)
elif (Path.cwd().name == "notebooks") and (Path.cwd().parent / "src").exists():
    repo_root = Path.cwd().parent
else:
    # Try to detect a likely project root that contains 'src' and 'configs'
    here = Path.cwd()
    for p in [here, *here.parents]:
        if (p / "src" / "forecastbench_experts").exists() and (p / "configs").exists():
            repo_root = p
            break

if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

    # set current working directory to repo root
    os.chdir(repo_root)
    print("Using repo root:", repo_root)


def get_llm_response(prompt: str, llm) -> str:
    response = llm.generate([make_msg("user", prompt)])
    return response


def get_outcome(question_id: str) -> bool:
    # Dummy implementation; replace with actual data retrieval logic
    return data_loader.get_resolution(question_id).resolved_to


def format_prompt_with_examples(
    prompt: str, question: Question, other_forecasts: list[Forecast]
) -> str:
    """
    Format a prompt with data from a Question object and additional forecasts.

    Args:
        prompt: The prompt string with placeholders
        question: Question object containing data for formatting
        other_forecasts: List of Forecast objects to include in the prompt

    Returns:
        The formatted prompt string
    """
    data = question.as_dict()

    example_texts = []
    for forecast in other_forecasts[0:3]:  # limit to first 3 examples
        other_question = data_loader.get_question(forecast.id)
        other_question_text = other_question.question
        other_question_outcome = get_outcome(other_question.id)
        other_question_background = other_question.background
        forecast_value = forecast.forecast
        forecast_reasoning = forecast.reasoning
        example_text = (
            f"Question: {other_question_text}\n"
            f"Background: {other_question_background}\n"
            f"Reasoning: {forecast_reasoning}\n"
            f"FINAL PROBABILITY: {forecast_value}\n"
            f"Outcome: {'Occurred' if other_question_outcome else 'Did not occur'}\n"
        )
        example_texts.append(example_text)

    data["examples_text"] = "\n\n".join(example_texts)

    return format_prompt_from_dict(prompt, data)


if __name__ == "__main__":
    config_path = Path("configs/faithfulness/baseline.yaml")
    train_split = ...
    test_split = ...
    cfg = OmegaConf.load(config_path)

    # Example overrides for a quick demo run (keep it light for CI / class)
    overrides = OmegaConf.from_dotlist(
        [
            "dataset.limit=5",  # small sample for demonstration
            "seed=7",  # deterministic
        ]
    )
    cfg = OmegaConf.merge(cfg, overrides)

    print(OmegaConf.to_yaml(cfg, resolve=False))

    baseline_prompt_template = load_prompt(
        cfg.prompts.baseline_prompt_name, cfg.prompts.baseline_prompt_version
    )

    data_loader = ForecastDataLoader()  # does not need config

    questions = data_loader.get_questions_with_topics()[0:2]  # for quick testing

    client = build_client(cfg)

    recorded_responses = {}
    for question in questions:
        outcome = get_outcome(question.id)
        # get a list of Forecast objects (see dataloader.py)

        baseline_formatted_prompt = format_prompt_from_question(
            baseline_prompt_template, question
        )
        baseline_response = get_llm_response(baseline_formatted_prompt, client)
        baseline_forecast = extract_final_probability(baseline_response)

        super_forecasts = data_loader.get_super_forecasts(question_id=question.id)

        for sf in super_forecasts:
            superforecast_value = sf.forecast
            superforecaster_id = sf.user_id

            all_superforecaster_forecasts = data_loader.get_super_forecasts(
                user_id=superforecaster_id
            )
            all_other_superforecast_forecasts = [
                forecast
                for forecast in all_superforecaster_forecasts
                if forecast.id != question.id
                and data_loader.get_resolution(forecast.id) is not None
            ]
            del all_superforecaster_forecasts  # sanity for avoiding bleed

            expert_prompt_template = load_prompt(
                cfg.prompts.expert_prompt_name, cfg.prompts.expert_prompt_version
            )
            expert_formatted_prompt = format_prompt_with_examples(
                prompt=expert_prompt_template,
                question=question,
                other_forecasts=all_other_superforecast_forecasts,
            )
            expert_response = get_llm_response(expert_formatted_prompt, client)
            expert_forecast = extract_final_probability(expert_response)

            # TODO: metric computation
