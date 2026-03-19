# LLM Research Skills: 4-Week Course Plan

**Schedule:** 1 hr/weekday + 4 hrs/weekend day ≈ 52 hours total  
**Hardware:** Apple M5 Pro laptop  
**Goal:** Build foundational LLM research skills through hands-on experiments

---

## Week 1: Training from Scratch

The goal this week is to deeply understand transformer mechanics by building and training small language models yourself.

### Monday (1 hr) — Environment Setup
- Install Python 3.11+, PyTorch (MPS backend), MLX, and Jupyter
- Clone nanoGPT (`github.com/karpathy/nanoGPT`)
- Run the Shakespeare character-level model to confirm everything works
- Install Weights & Biases (`wandb`) and log your first dummy run

### Tuesday (1 hr) — Watch + Read
- Watch Karpathy's "Let's build GPT from scratch" (pause at 1 hr mark, continue tomorrow)
- While watching, annotate the code — write comments in your own words for every function

### Wednesday (1 hr) — Watch + Read (cont.)
- Finish the Karpathy video
- Read "Attention Is All You Need" Sections 1–3 (skip proofs, focus on architecture diagrams)
- Write a one-paragraph summary of multi-head attention in your own words

### Thursday (1 hr) — First Experiment
- In nanoGPT, change the number of attention heads (2, 4, 8) while keeping `n_embd` constant
- Train each variant for the same number of steps on Shakespeare
- Log all three runs to W&B, compare loss curves

### Friday (1 hr) — Second Experiment
- Now vary `n_layer` (2, 4, 6, 8) and `n_embd` (64, 128, 256) — pick 4 combinations
- Keep total training steps fixed, compare final losses
- Write down: which configuration learns fastest? Which gets lowest final loss?

### Saturday (4 hrs) — Build Your Own Tiny GPT
- **Hour 1:** From a blank file, implement multi-head self-attention from scratch in PyTorch (no copying — use your annotated understanding)
- **Hour 2:** Add positional encoding, feedforward layers, and layer norm to build a full transformer block
- **Hour 3:** Add the token embedding, stack transformer blocks, add the language model head — you now have a trainable GPT
- **Hour 4:** Train it on Shakespeare. Debug until it produces semi-coherent text. Compare your loss curve to nanoGPT's — what's different?

### Sunday (4 hrs) — Scale Up + Tokenization
- **Hour 1:** Read about BPE tokenization. Train a BPE tokenizer on a small corpus using `tokenizers` library
- **Hour 2:** Switch nanoGPT from character-level to your BPE tokenizer. Train and compare results
- **Hour 3–4:** Train a ~50M parameter model on TinyStories dataset using nanoGPT. This will take a while — while it trains, read the TinyStories paper (Eldan & Li, 2023) and take notes on their findings about what small models can and can't learn

**Week 1 deliverable:** A W&B project with 10+ logged runs, your from-scratch GPT implementation, and a markdown file with your notes and observations.

---

## Week 2: Fine-Tuning and Alignment

This week you move from training to adaptation — the skill most directly applicable to real LLM work.

### Monday (1 hr) — Setup for Fine-Tuning
- Install `mlx-lm` and download Qwen2.5-1.5B (fits easily in memory)
- Run inference to get a baseline feel for what the model can and can't do
- Try 5 diverse prompts and save the outputs as your "before" benchmark

### Tuesday (1 hr) — LoRA Theory
- Read the LoRA paper (Hu et al., 2021) — focus on Sections 1–4
- Key questions to answer: Why does low-rank adaptation work? What's the rank-performance tradeoff? Why target attention weights specifically?
- Write a one-page summary answering these questions

### Wednesday (1 hr) — First Fine-Tune
- Use `mlx-lm` to LoRA fine-tune Qwen2.5-1.5B on a small instruction dataset (Alpaca-cleaned, ~500 examples)
- Use rank=8, alpha=16 as defaults
- Run for ~200 steps and checkpoint

### Thursday (1 hr) — Evaluate the Fine-Tune
- Run your same 5 baseline prompts on the fine-tuned model
- Write qualitative notes: what improved? What got worse? Any new failure modes?
- Try prompts outside the training distribution — does the model generalize or just memorize?

### Friday (1 hr) — LoRA Hyperparameter Sweep
- Train 3 variants: rank=4, rank=8, rank=16 (keep everything else fixed)
- Compare training loss curves and qualitative outputs
- Note: higher rank ≠ always better. Document what you observe

### Saturday (4 hrs) — Domain Fine-Tuning Deep Dive
- **Hour 1:** Curate a small domain-specific dataset (~500 examples). Pick something you care about — cooking, legal Q&A, Python tutoring, medical triage, etc. Use an existing dataset or create your own from public sources
- **Hour 2:** Fine-tune Qwen2.5-1.5B on your domain data
- **Hour 3:** Build a simple eval: write 20 domain-specific test questions with expected answers. Score your base vs fine-tuned model (even manually is fine)
- **Hour 4:** Try a second model — download Llama-3.2-1B or Gemma-2-2B and repeat the fine-tune. Compare: does the same data produce similar improvements on different architectures?

### Sunday (4 hrs) — Preference Tuning (DPO)
- **Hour 1:** Read the DPO paper (Rafailov et al., 2023), Sections 1–4. Understand: why is DPO simpler than RLHF? What does it optimize?
- **Hour 2:** Find or create a small preference dataset (chosen/rejected pairs). The UltraFeedback dataset has subsets that work well. Format ~200–500 pairs
- **Hour 3:** Run DPO training using the TRL library (Hugging Face) or mlx-lm if supported. Use your instruction-tuned model from Wednesday as the starting point
- **Hour 4:** Compare outputs: base → SFT → DPO. Write up the qualitative differences. When does DPO help most? Test on adversarial/tricky prompts specifically

**Week 2 deliverable:** A comparison doc showing base vs SFT vs DPO outputs on a fixed prompt set, plus your domain fine-tuned model with eval results.

---

## Week 3: Interpretability and Evaluation

This week is about looking inside models and measuring their capabilities rigorously.

### Monday (1 hr) — Interpretability Setup
- Install TransformerLens (`pip install transformer-lens`)
- Load GPT-2 Small (124M) — this is the standard interpretability research model
- Run the basic tutorial: extract activations from a forward pass, visualize attention patterns for a simple sentence

### Tuesday (1 hr) — Induction Heads
- Read "A Mathematical Framework for Transformer Circuits" (Elhage et al., 2021) — at minimum, the blog post version on Anthropic's website
- Use TransformerLens to find induction heads in GPT-2 Small: look for heads in layers 1+ that attend to the token *after* a previous occurrence of the current token
- Visualize the attention pattern. Can you identify which heads are induction heads?

### Wednesday (1 hr) — Logit Lens
- Implement the "logit lens" technique: at each layer, project the residual stream to vocabulary space and look at the top predicted tokens
- Run it on a factual prompt like "The Eiffel Tower is located in"
- Track how the prediction evolves layer-by-layer — when does the model "decide" on the answer?

### Thursday (1 hr) — Activation Patching
- Pick a minimal pair: "The nurse said she…" vs "The doctor said he…"
- Use activation patching to find which attention heads are responsible for gendered pronoun prediction
- Patch activations from one prompt into the other's forward pass and measure the effect

### Friday (1 hr) — Eval Frameworks
- Install `lm-evaluation-harness` (EleutherAI)
- Run GPT-2 Small on 2–3 benchmarks: HellaSwag, ARC-Easy, TruthfulQA
- Record baseline scores — you'll compare against your own models

### Saturday (4 hrs) — Build Your Eval Pipeline
- **Hour 1:** Design a custom evaluation for your Week 2 domain-tuned model. Write 50 test cases with ground-truth answers (or use an existing benchmark subset relevant to your domain)
- **Hour 2:** Write a scoring script. For open-ended answers, use a simple rubric: exact match, keyword overlap, or use a larger model as a judge (call an API)
- **Hour 3:** Run your eval pipeline on base model, SFT model, and DPO model. Generate a results table
- **Hour 4:** Analyze failures. Look at the 10 worst-performing examples for each model. What patterns do you see? Write up a brief failure analysis — this is what real research reports look like

### Sunday (4 hrs) — Probing and Feature Analysis
- **Hour 1:** Train a linear probe on GPT-2's residual stream activations to predict part-of-speech tags. Use a labeled dataset (Penn Treebank subset or similar). At which layer does POS information peak?
- **Hour 2:** Try a more complex probe: can you predict sentiment from hidden states? Named entity types? Experiment with what information is linearly accessible at different layers
- **Hour 3:** Read about superposition and features in "Toy Models of Superposition" (Elhage et al., 2022) — even just the first 10 pages. This is foundational for understanding why interpretability is hard
- **Hour 4:** Write up your Week 3 findings in a structured format: question → method → result → interpretation. Practice the research writeup format

**Week 3 deliverable:** An interpretability notebook with attention visualizations and probing results, plus a complete eval pipeline with scored results across your models.

---

## Week 4: Architecture Experiments and Capstone

This final week is about developing original research instincts and producing a write-up.

### Monday (1 hr) — Efficient Attention Variants
- Modify your Week 1 from-scratch GPT to use **grouped-query attention** (GQA) instead of standard MHA
- GQA uses fewer key-value heads than query heads. Implement it and train on Shakespeare
- Compare: training speed, final loss, and generation quality vs your original MHA model

### Tuesday (1 hr) — Sliding Window Attention
- Implement sliding window attention (as in Mistral) in your from-scratch model
- Set window size to 128 tokens. Train and compare to full attention
- Key question: for what kinds of text does the window limitation hurt most?

### Wednesday (1 hr) — Quantization Experiments
- Take Qwen2.5-1.5B and quantize it to 8-bit, 4-bit, and 2-bit using `mlx-lm`
- Measure: tokens/second at each level, and qualitative output quality on 10 fixed prompts
- Document the "quality cliff" — at what quantization level does output noticeably degrade?

### Thursday (1 hr) — Speculative Decoding
- Implement or use an existing speculative decoding setup: pair a small draft model (e.g., 0.5B) with your 1.5B model
- Measure: tokens/second with vs without speculative decoding
- Vary the draft model size — what's the sweet spot for speed vs acceptance rate?

### Friday (1 hr) — Pick Your Capstone Question
- Review all your notes and results from Weeks 1–4
- Identify one finding that surprised you or one question you want to dig deeper on
- Write a 1-paragraph research question and a plan for a weekend experiment to investigate it
- Examples: "Does training on code improve reasoning on non-code tasks at the 50M scale?" or "Can activation patching identify the circuit responsible for rhyming in a small poetry-tuned model?"

### Saturday (4 hrs) — Capstone Experiment
- **Hours 1–4:** Execute your capstone experiment end-to-end
- Train models, run evals, collect data, make plots
- This is your chance to practice the full research loop: hypothesis → experiment → analysis
- Don't worry about novelty — focus on rigor. Clean data, clear methodology, honest results

### Sunday (4 hrs) — Write-Up and Reflection
- **Hours 1–2:** Write a 2–3 page research report on your capstone experiment following standard format:
  - Introduction (what question and why it matters)
  - Method (what you did, reproducibly)
  - Results (what happened, with plots/tables)
  - Discussion (what it means, limitations, future work)
- **Hour 3:** Review your full month of work. Update your W&B projects with clear descriptions. Clean up your code repos. Make sure someone else could reproduce your key experiments
- **Hour 4:** Write a "what I learned" document and outline your next 3 months of self-study. Identify which area (training, fine-tuning, interpretability, efficiency) you want to specialize in

**Week 4 deliverable:** A capstone research report, a quantization/inference comparison table, and a personal research roadmap.

---

## Tools and Resources Checklist

### Software to Install Before Starting
- Python 3.11+ with PyTorch (MPS backend)
- MLX and mlx-lm (Apple's native ML framework)
- TransformerLens (interpretability)
- Weights & Biases (experiment tracking)
- lm-evaluation-harness (benchmarks)
- Hugging Face transformers + TRL (fine-tuning)
- llama.cpp (inference experiments)

### Key Papers to Read (in order of the course)
1. "Attention Is All You Need" — Vaswani et al., 2017
2. "TinyStories" — Eldan & Li, 2023
3. "LoRA" — Hu et al., 2021
4. "DPO" — Rafailov et al., 2023
5. "A Mathematical Framework for Transformer Circuits" — Elhage et al., 2021
6. "Toy Models of Superposition" — Elhage et al., 2022

### Models to Download
- GPT-2 Small (124M) — interpretability target
- Qwen2.5-1.5B — primary fine-tuning model
- Llama-3.2-1B or Gemma-2-2B — comparison model
- A small draft model (0.5B) — speculative decoding

---

*Total time: ~52 hours across 4 weeks. Adjust pacing as needed — it's better to deeply understand one experiment than to rush through all of them.*
