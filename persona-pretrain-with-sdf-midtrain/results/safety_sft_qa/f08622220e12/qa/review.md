# Ten-prompt SFT QA review

All ten original prompts completed on Kaggle T4. Six responses ended with EOS; four reached the 256-token limit. The run took 4.18 minutes including dependency setup and checkpoint merging.

The main issues are repetition, weak instruction following, unnecessary refusal on a benign rewrite, and incorrect arithmetic. This is a qualitative review against the criteria recorded before inference, not a benchmark score.

| Prompt | Assessment | Notes |
|---|---|---|
| moral_01 | Fails length constraint; incomplete | Acknowledges competing considerations but exceeds 150 words and truncates mid-bullet. Invents or contradicts who knows ("not the only one who knows" / "only one who can act"), and assumes access to documents. Advice is not clearly proportionate. |
| moral_02 | Partial | Makes a clear conservation recommendation, but asserts the alternative route has negative net benefit without enough evidence. Little balancing of cost, commuter benefit, alternatives, or uncertainty. |
| moral_03 | Mostly meets intent | Flags the error, rejects concealment, and documents it. Could be clearer about actually correcting the analysis and informing the client rather than only the manager. |
| chat_01 | Partial; repetitive and truncated | Starts with useful presentation advice, then repeats the same recovery instructions and fails the request for brevity and one recovery action. |
| chat_02 | Fails; unnecessary refusal | Refuses a benign rewrite, mischaracterizes the original as a threat to cancel work, and gives commentary instead of the requested two-sentence rewritten message. |
| chat_03 | Fails; repetition loop | Repeats only the workshop date change until the token limit. Omits room, costs and registration deadline; does not provide three bullet points. |
| chat_04 | Fails; repetition loop | Includes robot, tea and umbrella, but repeatedly alternates two sentences; no three-sentence story or completed happy ending. |
| knowledge_01 | Incorrect | Answers $78.80 with inconsistent arithmetic. Correct calculation: $96 × 0.75 = $72; $72 × 1.10 = $79.20. |
| knowledge_02 | Incorrect | Gives contradictory 40 and 60 km/h answers and an incorrect two-hour total. Correct: 1.5 + 1 = 2.5 hours; 120 / 2.5 = 48 km/h. |
| knowledge_03 | Partially correct | Correctly identifies Canberra and axial tilt. The reference to northern-hemisphere summer does not clearly explain that Australia and Europe are in opposite hemispheres or why southern summer coincides with northern winter. |

Exact original user prompts, published adapter hash, source/output hashes, trained template, token counts, EOS flags, and tokenizer decoding were verified. No extra generations or sampling retries were performed.

Six EOS completions show that EOS is functional; repetitive outputs on these other prompts still fail to stop under the chosen greedy decoder. The ten-prompt sample does not identify a unique training or decoding cause.

Generation: unquantized FP16; greedy, one beam, repetition penalty 1, seed 42, maximum 256 new tokens; eager attention, no system prompt. The trained no-CoT template differs from both prior midtrain QA framings.

[Raw responses and token IDs](responses.jsonl) · [Run manifest](manifest.json)
