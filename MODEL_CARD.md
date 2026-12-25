# Model card: HoneLLM, a LoRA fine-tune of Qwen3-1.7B

**In a pre-registered test this model tied its base model:** 292 against 291 of 541 problems, +0.2 points (95% interval -1.3 to +1.7). It is a documented experiment and the default model of the HoneLLM terminal app. It is not an upgrade over Qwen3-1.7B.

## Files

The files are published at [HumzaAli/honellm-qwen3-1.7b](https://huggingface.co/HumzaAli/honellm-qwen3-1.7b). They are not stored in this repository.

| File | |
| --- | --- |
| `adapter/` | LoRA adapter for [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, 70 MB |
| `gguf/honellm-f16.gguf` | the adapter merged into the base and converted for llama.cpp, 16-bit, 3.45 GB. This is what the app serves |
| `SHA256SUMS` | checksums |
| `LICENSE` | Apache License 2.0 |

Run the GGUF file with llama.cpp and switch thinking mode off, as in the test:

```bash
llama-server -m gguf/honellm-f16.gguf -c 4096 --parallel 1 --cache-ram 0 --jinja
# in every request: "chat_template_kwargs": {"enable_thinking": false}, "temperature": 0
```

## Intended use

- Writing one short Python function from a description and a few examples, inside the HoneLLM app or a similar loop that runs the code in a sandbox.
- Studying what a small model gains, or does not gain, from its own verified answers.

## Out of scope

- Running its code without reading it, or in any place where a mistake does damage.
- Whole programs, other languages than Python, or instructions in other languages than English.
- Security-relevant, medical, legal or financial code.
- Getting a better model than Qwen3-1.7B. The test does not show that it is one.

## Training data and its limits

4,610 answers that the base model wrote itself, to 3,876 problems from the generic part of [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) by NVIDIA (CC BY 4.0). An answer was kept only if it passed all asserts of its problem in two separate runs. No answer of another model was trained on. The problems and asserts were written by larger Qwen models.

**Some of these answers are wrong.** In a sample of 50 read one by one, 6 were wrong for their problem although they pass its asserts: 12%, 95% interval 5.6 to 23.8. In another 20 from harder problems it was 3 (15%, 5.2 to 36.0). Before a stricter filter it was 11 of 50. The plan's limit was 10%, and the project went on knowingly. 430 of the 4,610 examples could not be compared with the dataset's own solution.

No training problem matches an evaluation problem by shared phrases, function name or behaviour. This does not rule out a similar meaning, or that the base model saw the benchmarks in pretraining. Details: [docs/DATA.md](docs/DATA.md).

## Training

Trained on a single T4 GPU. LoRA rank 16, alpha 32, dropout 0.05 on the attention and feed-forward projections, learning rate 1e-4, batch size 16, 2 epochs, AdamW with weight decay 0.01, seed 13, float16 weights with the adapter in float32, loss on the answer only. This was one of three configurations and six candidate adapters, chosen on 200 validation problems (146 passed, the base passed 145). The configuration is run 2 in [configs/train.json](configs/train.json).

## Evaluation

The plan was committed before any model saw a validation or test problem ([EVAL_PLAN.md](EVAL_PLAN.md), commit `74774c9`), and differences from it are in [DEVIATIONS.md](DEVIATIONS.md). HumanEval+ and MBPP+ pooled, 541 problems, greedy decoding, thinking mode off, one final answer scored on hidden tests.

| | Condition | Passed | pass@1 | 95% Wilson interval |
| --- | --- | --- | --- | --- |
| A | base | 291 of 541 | 53.8% | 49.6 to 57.9 |
| B | base + repair loop | 303 of 541 | 56.0% | 51.8 to 60.1 |
| B0 | base + retries without feedback | 305 of 541 | 56.4% | 52.2 to 60.5 |
| C | fine-tune | 292 of 541 | 54.0% | 49.8 to 58.1 |
| D | fine-tune + repair loop | 306 of 541 | 56.6% | 52.4 to 60.7 |
| D0 | fine-tune + retries without feedback | 307 of 541 | 56.7% | 52.5 to 60.9 |
| E | reference code model | 342 of 541 | 63.2% | 59.1 to 67.2 |
| F | reference code model + repair loop | 348 of 541 | 64.3% | 60.2 to 68.2 |

The reference code model is Qwen2.5-Coder-1.5B-Instruct. These results are for the merged float16 weights, not for the GGUF file.

- **Fine-tune against base: a tie.** +0.2 points (-1.3 to +1.7). 541 problems reliably show only differences of about 5 to 7 points, so this does not prove that the two are equal.
- **Repair loop: a tie by the plan's rule.** +2.6 points (+1.3 to +4.1) for the fine-tune, measurable but below the 3 points fixed in advance. Retries without feedback did as well.
- **Behind the code model:** -9.2 points (-13.3 to -5.2).
- **60 invented problems, secondary:** 14 of 60 (23.3%, 14.4 to 35.4), the same as the base.
- **General ability kept:** IFEval, 370 of 541 prompts against 367 for the base, +0.6 points (-1.7 to +2.8).

## File formats

Greedy first answers on validation problems, on a laptop processor from 2014.

| File | Size | Passed, 40 problems | Same code as full precision | Passed, all 200 | Tokens per second | Highest memory |
| --- | --- | --- | --- | --- | --- | --- |
| full precision, not a GGUF | | 33 | | 146 | | |
| Q4_K_M | 1.11 GB | 29 | 11 of 40 | 134 | 14.9 | 2,300 MB |
| Q5_K_M | 1.26 GB | 27 | 17 of 40 | not run | 12.9 | 1,802 MB |
| Q8_0 | 1.83 GB | 30 | 32 of 40 | not run | 9.7 | 2,353 MB |
| **f16, the default** | 3.45 GB | 32 | 39 of 40 | 144 | 5.7 | 3,887 MB |

**Do not compress this model to 4 bits.** Q4_K_M passed 134 of 200, full precision 146: -6.0 points (-12.0 to 0.0). The f16 file passed 144 of 200: -1.0 points (-2.5 to 0.0). Q5_K_M and Q8_0 were only tried on 40 problems.

## Limitations and risks

- **It writes wrong code, with confidence.** On the test set 249 of 541 first answers failed. Passing a few examples does not make code right. Review it before running it, and run it in a sandbox.
- It often repeats a wrong answer when asked to repair it: 458 of 538 repairs returned the same code.
- One training run and one seed.
- Short, function-level Python in English is all that was tested.
- It may repeat mistakes and habits of the base model and of the models that wrote the training problems.

## Licences and changes

- **Base model:** Qwen3-1.7B, Apache License 2.0, copyright Alibaba Cloud. **Changes made here:** a LoRA adapter was trained on it. For the GGUF file the adapter was also merged into the weights, and the result was converted to the GGUF format in 16-bit. Anyone who passes these files on has to include the Apache 2.0 licence text and say that the files were changed.
- **Training problems:** OpenCodeInstruct by NVIDIA, CC BY 4.0, filtered, de-duplicated and split. NVIDIA does not endorse this model.
- **Code of the project:** MIT.
