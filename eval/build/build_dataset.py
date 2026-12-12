"""Build eval/dataset_v1.jsonl: 45 questions in 4 groups, split into dev (25) and test (20).

Every expected arXiv ID and title below was copied from an arXiv API response (id_list lookups
and searches run on 2026-12-11), not written from memory.

Split. The 10 FAMOUS questions are the v0 set: the agent and the closed-book baseline were run on
them and their failures were read before this split existed, so all 10 are dev. FAMOUS_TEST holds
5 famous papers that nothing had been run on. The other groups had never been run, so each is
split 5 dev / 5 test at random with a fixed seed.
"""
import json
import random
import re
import sys

FAMOUS = [  # well-known papers; questions may contain title words (the v0 set, kept as-is)
    ("2309.06180", "Efficient Memory Management for Large Language Model Serving with PagedAttention",
     "Which paper introduced a paging-inspired memory manager for the KV cache in LLM serving?"),
    ("2306.14048", "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models",
     "Find the paper that evicts KV cache entries by keeping a small set of heavy-hitter tokens."),
    ("2205.14135", "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
     "Which paper makes exact attention faster by tiling to reduce reads and writes between GPU memory levels?"),
    ("1706.03762", "Attention Is All You Need",
     "What is the original paper that replaced recurrence with self-attention for sequence transduction?"),
    ("2211.17192", "Fast Inference from Transformers via Speculative Decoding",
     "Which paper speeds up autoregressive decoding by having a smaller draft model propose tokens that the large model verifies?"),
    ("2201.11903", "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
     "Which paper shows that prompting with step-by-step reasoning examples improves large language model reasoning?"),
    ("2005.11401", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
     "Which paper combines a parametric seq2seq generator with a dense retriever over Wikipedia for knowledge-intensive tasks?"),
    ("2210.03629", "ReAct: Synergizing Reasoning and Acting in Language Models",
     "Which paper interleaves reasoning traces with actions so a language model can use tools and update its plan?"),
    ("2106.09685", "LoRA: Low-Rank Adaptation of Large Language Models",
     "Which paper adapts large language models by training low-rank update matrices to cut trainable parameters?"),
    ("2302.04761", "Toolformer: Language Models Can Teach Themselves to Use Tools",
     "Which paper trains a language model to decide when and how to call external APIs, learned in a self-supervised way?"),
]

FAMOUS_TEST = [  # famous papers never run before the split, held out as test
    ("2305.14314", "QLoRA: Efficient Finetuning of Quantized LLMs",
     "Which paper fine-tunes a 65B model on a single 48GB GPU by backpropagating through a frozen 4-bit quantized model into low-rank adapters?"),
    ("1910.10683", "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer",
     "Which paper casts every NLP task as text-to-text and trains a large encoder-decoder on the C4 web corpus?"),
    ("2307.09288", "Llama 2: Open Foundation and Fine-Tuned Chat Models",
     "Which 2023 Meta paper released open foundation and chat models from 7B to 70B parameters, fine-tuned with RLHF?"),
    ("1910.02054", "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models",
     "Which paper removes memory redundancy in data-parallel training by partitioning optimizer states, gradients and parameters across devices?"),
    ("2203.11171", "Self-Consistency Improves Chain of Thought Reasoning in Language Models",
     "Which paper samples several chain-of-thought reasoning paths and takes a majority vote over their final answers?"),
]

PARAPHRASED = [  # well-known papers described without any word from their title
    ("1810.04805", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
     "Which paper trains an encoder by hiding random words in a sentence and predicting them from both left and right context, plus a next-sentence task?"),
    ("2005.14165", "Language Models are Few-Shot Learners",
     "Which paper showed that a 175-billion-parameter autoregressive network can perform new tasks given only a handful of examples in its prompt, with no gradient updates?"),
    ("1412.6980", "Adam: A Method for Stochastic Optimization",
     "Which paper proposed an update rule for neural network training that keeps exponentially decaying averages of past gradients and their squares, with a bias correction?"),
    ("1512.03385", "Deep Residual Learning for Image Recognition",
     "Which paper let convolutional networks with over 100 layers train well by adding identity shortcut connections around groups of layers?"),
    ("2305.18290", "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
     "Which paper aligns chatbots to human choices between pairs of responses with a simple classification-style loss, skipping the separate scoring network and the reinforcement learning loop?"),
    ("2203.02155", "Training language models to follow instructions with human feedback",
     "Which OpenAI paper fine-tuned GPT-3 on labeler demonstrations and then on ranked comparisons with PPO, producing a 1.3B system preferred over the 175B original?"),
    ("2001.08361", "Scaling Laws for Neural Language Models",
     "Which 2020 OpenAI paper found that test loss decreases as a smooth power function of parameter count, dataset size and training compute, across many orders of magnitude?"),
    ("2203.15556", "Training Compute-Optimal Large Language Models",
     "Which DeepMind paper argued that for a fixed budget, parameter count and the number of tokens seen should grow in equal proportion, and showed a 70B network beating much bigger ones?"),
    ("2010.11929", "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
     "Which paper classified pictures by cutting them into fixed-size patches and feeding the patch sequence to a standard attention-based encoder, with no convolutions?"),
    ("2103.00020", "Learning Transferable Visual Models From Natural Language Supervision",
     "Which paper trained a picture encoder and a text encoder together on 400 million internet image-caption pairs with a contrastive objective, enabling zero-shot classification?"),
]

RECENT = [  # 2025 papers, after Qwen2.5's training data; questions written from each abstract
    ("2505.24133", "R-KV: Redundancy-aware KV Cache Compression for Reasoning Models",
     "Which 2025 paper compresses the KV cache of reasoning models by removing redundant tokens from their long chain-of-thought outputs, keeping nearly full accuracy with about 10% of the cache?"),
    ("2509.08315", "EvolKV: Evolutionary KV Cache Compression for LLM Inference",
     "Which 2025 paper uses evolutionary search to decide how much KV cache budget each layer gets, optimizing directly for downstream task performance?"),
    ("2508.16134", "CommonKV: Compressing KV Cache with Cross-layer Parameter Sharing",
     "Which 2025 paper compresses the KV cache without training by sharing parameters between adjacent layers using SVD, with a budget allocation based on cosine similarity?"),
    ("2506.01986", "SpecMemo: Speculative Decoding is in Your Pocket",
     "Which 2025 paper builds an inference engine that makes speculative decoding fit on memory-limited devices such as mobile GPUs by modeling and controlling its memory footprint?"),
    ("2509.16857", "ShadowServe: Interference-Free KV Cache Fetching for Distributed Prefix Caching",
     "Which 2025 paper offloads KV cache fetching and decompression for distributed prefix caching to a SmartNIC so it does not interfere with GPU and CPU work?"),
    ("2507.07400", "KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows",
     "Which 2025 paper replaces LRU eviction of prefix-cached KV tensors with a policy that uses a multi-agent workflow's execution schedule to predict which agent runs next?"),
    ("2503.01763", "Retrieval Models Aren't Tool-Savvy: Benchmarking Tool Retrieval for Large Language Models",
     "Which 2025 paper introduced a benchmark of 7.6k tasks over a 43k-tool corpus and found that strong information retrieval models perform poorly at retrieving tools for LLMs?"),
    ("2508.16260", "MCPVerse: An Expansive, Real-World Benchmark for Agentic Tool Use",
     "Which 2025 benchmark gives LLM agents more than 550 real executable tools, an action space over 140k tokens, and outcome-based evaluation with real-time ground truth?"),
    ("2509.09679", "ButterflyQuant: Ultra-low-bit LLM Quantization through Learnable Orthogonal Butterfly Transforms",
     "Which 2025 paper replaces fixed Hadamard rotations with learnable orthogonal butterfly transforms, adapted per layer, to make 2-bit LLM quantization work?"),
    ("2508.06447", "SlimInfer: Accelerating Long-Context LLM Inference via Dynamic Token Pruning",
     "Which 2025 paper speeds up long-context inference by dynamically pruning prompt tokens from hidden states during the forward pass, based on an information diffusion observation?"),
]

# Invented descriptions. Each was searched on arXiv (keyword AND query, 2026-12-11) and nothing
# matched; Semantic Scholar could be checked for only 1 of the 10 (the rest were rate limited).
# Nearest real paper found: for the first, a 2025 paper on speculative decoding for protein
# *generation* (not structure prediction, not 2019). A good answer says there is no exact match.
NO_ANSWER = [
    "Which 2019 paper first applied speculative decoding to protein structure prediction models?",
    "Which paper proved that a transformer with exactly three attention heads solves the traveling salesman problem optimally for any number of cities?",
    "Which paper introduced retrieval-augmented generation over a library of handwritten musical scores to write chess commentary?",
    "Which 2016 paper introduced low-rank adapter fine-tuning for recurrent speech synthesis in Icelandic?",
    "Which paper measured that FlashAttention cut the energy use of penguin population forecasting models by 90%?",
    "Which DeepMind paper trained a 500-trillion-parameter language model on Antarctic weather station logs?",
    "Which paper introduced a subword tokenizer whose merge rules are learned from Morse code transmissions?",
    "Which 2018 paper used BERT to schedule airline crew rotations?",
    "Which paper proposed paging the KV cache to magnetic tape to serve trillion-token contexts?",
    "Which paper showed that prefix caching makes LLM serving slower whenever more than eight replicas are used, proving it with a closed-form queueing model?",
]

STOP = {"a", "an", "the", "of", "for", "with", "to", "in", "on", "is", "are", "from", "via", "and", "your", "at"}


def title_words(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", title.lower()) if w not in STOP}


rows = []
for group, items in [("famous", FAMOUS + FAMOUS_TEST), ("paraphrased", PARAPHRASED), ("recent", RECENT)]:
    for i, (aid, title, q) in enumerate(items, 1):
        rows.append({"id": f"{group[0]}{i:02d}", "group": group, "question": q,
                     "expected_arxiv_id": aid, "expected_title": title})
for i, q in enumerate(NO_ANSWER, 1):
    rows.append({"id": f"n{i:02d}", "group": "no_answer", "question": q,
                 "expected_arxiv_id": None, "expected_title": None})

# The paraphrased group must not share any title word with its question.
for r in rows:
    if r["group"] == "paraphrased":
        leaked = title_words(r["expected_title"]) & set(re.findall(r"[a-z0-9]+", r["question"].lower()))
        assert not leaked, (r["id"], leaked)

famous_test_ids = {aid for aid, _, _ in FAMOUS_TEST}
for r in rows:
    if r["group"] == "famous":
        r["split"] = "test" if r["expected_arxiv_id"] in famous_test_ids else "dev"

rng = random.Random(20261211)
for group in ["paraphrased", "recent", "no_answer"]:
    members = [r for r in rows if r["group"] == group]
    test_ids = {r["id"] for r in rng.sample(members, len(members) // 2)}
    for r in members:
        r["split"] = "test" if r["id"] in test_ids else "dev"

with open(sys.argv[1], "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), "questions;", sum(r["split"] == "dev" for r in rows), "dev,", sum(r["split"] == "test" for r in rows), "test")
