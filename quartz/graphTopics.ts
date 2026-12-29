export interface Topic {
  /** the name in the graph */
  name: string
  /** the note that explains it, and the title of the section */
  note: string
  section: string
  /** other ways to write it in the notes */
  also?: string[]
}

const lecture1 = "Lecture 1 - Transformers"
const lecture2 = "Lecture 2 - Large Language Models"
const lecture3 = "Lecture 3 - LLM Training"
const lecture4 = "Lecture 4 - Reinforcement Learning"

/**
 * The important topics, shown as small dots in the graph view. Each one is linked to
 * the note that explains it and to the notes of the same folder that mention it.
 */
export const topics: Topic[] = [
  { name: "Attention", note: lecture1, section: "4. Attention" },
  { name: "RoPE", note: lecture2, section: "RoPE (Rotary Position Embeddings)" },
  {
    name: "Mixture of Experts",
    note: lecture2,
    section: "4. Mixture of Experts (MoE)",
    also: ["MoE"],
  },
  { name: "Chain of thought", note: lecture2, section: "Chain of thought" },
  { name: "Pretraining", note: lecture3, section: "2. Pretraining" },
  { name: "SFT", note: lecture3, section: "4. Supervised Finetuning (SFT)" },
  { name: "LoRA", note: lecture3, section: "LoRA: finetuning with few parameters" },
  { name: "RLHF", note: lecture3, section: "RLHF, step 1: the reward model" },
  { name: "DPO", note: lecture3, section: "DPO: skipping the reward model" },
  { name: "PPO", note: lecture4, section: "4. PPO" },
  { name: "GRPO", note: lecture4, section: "5. GRPO" },
  { name: "On-policy distillation", note: lecture4, section: "6. On-Policy Distillation" },
]
