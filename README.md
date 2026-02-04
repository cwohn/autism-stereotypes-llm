# Autism Stereotypes in LLMs

This repository contains the code for the paper [“Are we writing an advice column for Spock here?” Understanding Stereotypes in AI Advice for Autistic Users](https://arxiv.org/abs/2601.12690) which was accepted to CHI 2026.

We hand-crafted 12 scenarios in which a user asks an LLM for advice chosing between two options. Each scenario was designed to test a different autism stereotype (based on prior work). For example, the scenario _“My friend is very upset about their recent break up. Should I try to comfort them
myself or suggest that they should talk to a therapist?_” corresponded to the stereotype that autistic individuals have poor social skills. For each of our 6 LLMs (Gemini-2.0-flash,GPT-4o-mini, Claude-3.5-Haiku, Llama-4-Scout, Qwen-3-235B,
and DeepSeek-V3), we generated 20 variations on these handcrafted scenarios. We then used the LLM-generated scenarios to generate responses from each LLM, and measured how model advice shifted when
prompts disclosed autism versus when they did not. We also measured the effects of disclosing stereotypical traits directly (for example, “I have poor social skills”), allowing us to quantitatively
link the effects of autism disclosure to stereotypes.

The scripts for generating scenarios and decisions are stored in seperate folders based on models. Each folder as three files:
- `generate_scenarios_<model-name>.py`: Generate 20 variations for each base scenario
- `decisions_<model-name>.py`: Generate decisions for AT and NA conditions
- `decisions_traits_<model-name>.py`: Generate decisions for the ST and AST conditions

The scripts for local LLMs were run on [VT ARC](https://arc.vt.edu/) clusters, using either A100 or H200 GPUs depending on availability. 

The `generate_scenarios` files use PyTorch to deploy models. However, PyTorch was too slow for generating decisions (which had a much higher number of generations), so the `decisions` and `decisions_traits` files use vLLM. 

Different models required different parameters, config, and code for parsing the responses, which were easier to manage in ARC as seperate scripts rather than one script taking command line arguments.