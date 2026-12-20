import type { LlmFigure } from "../llm/figure-types";
import {
  FIG_ATTENTION_WEIGHTS,
  FIG_CAUSAL_ISOLATION,
  FIG_CROSS_FLOW,
  FIG_CROSS_MASK,
  FIG_DECODER_LAYER,
  FIG_ENC_DEC_FLOW,
  FIG_ENCODER_STACK,
  FIG_FAMILIES,
  FIG_MASKS,
  FIG_MLM,
  FIG_MODERN_MASKS,
  FIG_NEXT_TOKEN,
  FIG_ORIGINAL,
  FIG_SIZES,
  FIG_TEACHER_FORCING,
  SIZE_ROWS,
} from "../transformer-architectures/lesson-figures";
import type { Lesson, LessonBlock, LessonChapter, LessonSection } from "./types";

/**
 * Learn content for Module 07: Transformer Architectures. Every figure is a real forward pass of a
 * small SYNTHETIC model (content/transformer-architectures/model-data.ts) through lib/architectures,
 * which reuses the attention and block libraries. The weights are seeded, never trained.
 *
 * Sources (checked): Vaswani et al. (2017) “Attention Is All You Need” (§3.1, Figure 1, §3.2.3);
 * Devlin et al. (2019) “BERT” (§3.1, masked LM and NSP, model sizes); Radford et al. (2018)
 * “Improving Language Understanding by Generative Pre-Training”; Radford et al. (2019) GPT-2 report;
 * Raffel et al. (2020) “Exploring the Limits of Transfer Learning with a Unified Text-to-Text
 * Transformer” (T5, §3.2 architectures and prefix LM masks, span corruption); Touvron et al. (2023)
 * “LLaMA”; Jiang et al. (2023) “Mistral 7B” (sliding-window attention); Williams & Zipser (1989) on
 * teacher forcing; Hugging Face Transformers documentation (BertModel, GPT2Model, T5Model).
 */

const figure = (f: LlmFigure): LessonBlock => ({ type: "llm", figure: f });
const LAB = "/learn/transformer-architectures/experiment";
const COURSE = "/learn/transformer-architectures/implement";
const fmt = (v: number) => v.toLocaleString("en-US");

const SECTIONS: readonly LessonSection[] = [
  {
    id: "original-transformer",
    title: "The original Transformer",
    objective: "Describe the encoder–decoder architecture of Vaswani et al. (2017) and how its two stacks connect.",
    blocks: [
      figure(FIG_ORIGINAL),
      { type: "paragraph", text: "The original Transformer was built for translation. An encoder of 6 blocks reads the whole source sentence at once and produces one contextual vector per source token, called the memory. A decoder of 6 layers produces the target one token at a time. Each decoder layer has three sub-layers: masked (causal) self-attention over the target so far, cross-attention that reads the encoder memory, and a feed-forward network. Every sub-layer has a residual connection followed by LayerNorm (Post-LN)." },
      { type: "paragraph", text: "Modules 05 and 06 already built every part: multi-head attention, FFNs, residuals, norms and blocks. This module assembles them into whole models. The examples use a tiny synthetic model (12-token vocabulary, d_model = 8, 2 heads, 2 layers per stack) whose weights are seeded, not trained: every forward pass is real, but the outputs have no linguistic meaning." },
      { type: "related", items: [{ label: "Compare the three families' tensor flows", href: `${LAB}#families`, kind: "experiment" }, { label: "Implement architecture configuration", href: `${COURSE}#configuration`, kind: "implement" }] },
      { type: "check", questions: [{ question: "In the original Transformer, where does a decoder layer get information about the source sentence?", options: ["Cross-attention to the encoder output", "Its own self-attention", "The FFN", "The positional encodings"], answer: 0, explanation: "Cross-attention takes keys and values from the encoder memory." }] },
    ],
  },
  {
    id: "encoder-stack",
    title: "The encoder stack",
    objective: "Trace a source sequence through the encoder and name what its output is.",
    blocks: [
      figure(FIG_ENCODER_STACK),
      { type: "paragraph", text: "The encoder embeds each source token, adds positions once, and applies N blocks of (bidirectional self-attention + FFN). Because nothing in the source is hidden, every token attends to every other real token. The output has the source's shape, [n_s × d_model], and is computed once per input: every decoder layer reuses it." },
      { type: "related", items: [{ label: "Run the encoder-only forward pass", href: `${LAB}#encoder`, kind: "experiment" }, { label: "Implement the encoder stack", href: `${COURSE}#encoder-stack`, kind: "implement" }] },
      { type: "check", questions: [{ question: "What shape is the encoder output for a 7-token source with d_model = 8?", options: ["[7 × 8]", "[8 × 7]", "[1 × 8]", "[7 × 7]"], answer: 0, explanation: "One contextual vector per source token." }] },
    ],
  },
  {
    id: "decoder-stack",
    title: "The decoder stack",
    objective: "List the three sub-layers of an encoder–decoder decoder layer.",
    blocks: [
      figure(FIG_DECODER_LAYER),
      { type: "paragraph", text: "A decoder layer of the original Transformer has three sub-layers instead of two: causal self-attention over the target, cross-attention to the encoder memory, and the FFN, each with its own residual and norm. The target input is the reference shifted right by one position, starting with a start token such as <bos>." },
      { type: "related", items: [{ label: "Implement the encoder–decoder decoder layer", href: `${COURSE}#decoder-layer`, kind: "implement" }] },
      { type: "check", questions: [{ question: "How many sub-layers does an original-Transformer decoder layer have?", options: ["3", "2", "1", "4"], answer: 0, explanation: "Self-attention, cross-attention, FFN." }] },
    ],
  },
  {
    id: "bidirectional-attention",
    title: "Bidirectional self-attention",
    objective: "Explain what a bidirectional mask allows and what it still blocks.",
    blocks: [
      figure(FIG_MASKS),
      { type: "paragraph", text: "An encoder's self-attention is bidirectional: a token may attend to tokens before and after it. The only blocked keys are padding positions, which pad shorter sequences in a batch to a common length. A token's representation therefore depends on its whole context, which is ideal for understanding tasks but means the encoder cannot be used to generate text left to right." },
      figure(FIG_ATTENTION_WEIGHTS),
      { type: "related", items: [{ label: "Compare bidirectional and causal attention", href: `${LAB}#masks`, kind: "experiment" }, { label: "Implement encoder attention masks", href: `${COURSE}#encoder-masks`, kind: "implement" }] },
      { type: "check", questions: [{ question: "In a bidirectional encoder, which keys are blocked?", options: ["Only padding keys", "All later keys", "All earlier keys", "None, ever"], answer: 0, explanation: "Earlier and later real tokens are both visible." }] },
    ],
  },
  {
    id: "causal-attention",
    title: "Causal self-attention",
    objective: "State the causal rule and verify that later tokens cannot influence earlier outputs.",
    blocks: [
      { type: "paragraph", text: "A decoder predicts each token from the tokens before it, so its self-attention must not look ahead: query i may use keys j ≤ i. With that mask, an output at position i is a function of tokens 0 … i only. Changing a later token cannot change it, which the figure below checks numerically." },
      figure(FIG_CAUSAL_ISOLATION),
      { type: "paragraph", text: "Causal isolation is also what makes training efficient: one forward pass over a sequence of n tokens yields n predictions, each made from exactly the prefix it would see at generation time." },
      { type: "related", items: [{ label: "Implement decoder causal masks", href: `${COURSE}#causal-masks`, kind: "implement" }] },
      { type: "check", questions: [{ question: "In a decoder-only model, the output at position 2 depends on…", options: ["tokens 0, 1 and 2", "all tokens", "tokens 2 onwards", "token 2 only"], answer: 0, explanation: "j ≤ i." }] },
    ],
  },
  {
    id: "cross-attention",
    title: "Cross-attention",
    objective: "Compute cross-attention with different source and target lengths.",
    blocks: [
      figure(FIG_CROSS_MASK),
      { type: "formula", caption: "Cross-attention", expression: "Q = Y·Wq [n_t × d_k]      K = M·Wk, V = M·Wv [n_s × d_k]\nCrossAttn(Y, M) = softmax(Q·Kᵀ / √d_k + M_pad) · V   → [n_t × d_v]", where: [{ symbol: "Y", meaning: "decoder states (the target so far)" }, { symbol: "M", meaning: "encoder memory (the source)" }, { symbol: "M_pad", meaning: "blocks padded source tokens" }] },
      figure(FIG_CROSS_FLOW),
      { type: "paragraph", text: "Cross-attention is ordinary multi-head attention with two inputs: queries come from the decoder, keys and values from the encoder. The score matrix is [n_t × n_s], so the source and target lengths may differ. No causal mask is needed (the source is fully known); only source padding is blocked. A GPT-style decoder-only model has no encoder, so it has no cross-attention at all." },
      { type: "related", items: [{ label: "Configure source and target lengths", href: `${LAB}#cross`, kind: "experiment" }, { label: "Implement cross-attention", href: `${COURSE}#cross-attention`, kind: "implement" }] },
      { type: "check", questions: [{ question: "In cross-attention, the keys and values come from…", options: ["the encoder output", "the decoder states", "the embeddings only", "the previous layer's queries"], answer: 0, explanation: "Q from the decoder; K, V from the encoder memory." }] },
    ],
  },
  {
    id: "encoder-only",
    title: "Encoder-only models",
    objective: "Describe BERT-style models and what they are used for.",
    blocks: [
      figure(FIG_FAMILIES),
      { type: "paragraph", text: "An encoder-only model keeps just the encoder: bidirectional blocks with a task head on top. BERT (Devlin et al., 2019) is trained with masked language modelling: 15% of input tokens are selected and the model predicts them from both sides (80% replaced by [MASK], 10% by a random token, 10% left unchanged). BERT-base has 12 layers, d_model = 768, 12 heads and about 110 M parameters. Its outputs feed classifiers, taggers and embedding-based search." },
      figure(FIG_MLM),
      { type: "related", items: [{ label: "Run the encoder-only forward pass", href: `${LAB}#encoder`, kind: "experiment" }, { label: "Implement task-specific heads", href: `${COURSE}#vocabulary-head`, kind: "implement" }] },
      { type: "check", questions: [{ question: "Why is BERT not used to generate long text left to right?", options: ["Its attention is bidirectional, trained to fill in masked tokens using both sides", "It has no FFN", "It has no positional information", "It has too few layers"], answer: 0, explanation: "It never learned to predict from a prefix alone." }] },
    ],
  },
  {
    id: "decoder-only",
    title: "Decoder-only models",
    objective: "Describe GPT-style models and distinguish their block from the original decoder layer.",
    blocks: [
      { type: "paragraph", text: "A decoder-only model keeps just a stack of causal self-attention blocks, a final norm and an LM head that maps each position to vocabulary logits. GPT (Radford et al., 2018) and GPT-2 (2019) use Pre-LN blocks with LayerNorm and GELU; LLaMA (2023) uses RMSNorm, SwiGLU and RoPE. Unlike the original decoder layer, the block has only two sub-layers: there is no cross-attention because there is no encoder." },
      figure(FIG_NEXT_TOKEN),
      { type: "related", items: [{ label: "Run the decoder-only forward pass", href: `${LAB}#decoder`, kind: "experiment" }, { label: "Implement the decoder-only stack", href: `${COURSE}#decoder-only`, kind: "implement" }] },
      { type: "check", questions: [{ question: "Does a GPT-style block contain cross-attention?", options: ["No: there is no encoder to attend to", "Yes, to the previous layer", "Yes, to the prompt", "Only at inference"], answer: 0, explanation: "Two sub-layers: causal self-attention and FFN." }] },
    ],
  },
  {
    id: "encoder-decoder",
    title: "Encoder–decoder models",
    objective: "Run a complete encoder–decoder forward pass and say when this family fits.",
    blocks: [
      { type: "paragraph", text: "An encoder–decoder model encodes the input once and decodes the output with cross-attention at every layer. T5 (Raffel et al., 2020) casts every task as text-to-text with this architecture and pre-trains it with span corruption: spans of the input are replaced by sentinel tokens and the decoder reconstructs them. The family suits tasks with a clear input and output, such as translation and summarisation." },
      { type: "paragraph", text: "In the forward pass below, a 7-token source (one padding) and a 4-token target produce logits [4 × 12]: one next-token distribution per target position. Changing a padded source token changes nothing; changing a real source token changes every target position." },
      figure(FIG_ENC_DEC_FLOW),
      { type: "related", items: [{ label: "Run the encoder–decoder forward pass", href: `${LAB}#enc-dec`, kind: "experiment" }, { label: "Implement the complete forward pass", href: `${COURSE}#encoder-decoder`, kind: "implement" }] },
      { type: "check", questions: [{ question: "How often is the encoder run while the decoder generates 10 tokens?", options: ["Once: its output is reused", "10 times", "Once per layer", "Never"], answer: 0, explanation: "The memory depends only on the source." }] },
    ],
  },
  {
    id: "training-objectives",
    title: "Training objectives",
    objective: "Distinguish masked language modelling, next-token prediction and conditional generation, and explain teacher forcing.",
    blocks: [
      {
        type: "table",
        caption: "What each family learns to predict",
        columns: ["Objective", "Family", "Input", "Predict"],
        rows: [
          ["Masked language modelling", "Encoder-only (BERT)", "text with some tokens masked", "the masked tokens, from both sides"],
          ["Next-token prediction", "Decoder-only (GPT)", "text", "each next token, from its prefix"],
          ["Conditional generation", "Encoder–decoder (T5)", "source text", "the target text, token by token"],
        ],
      },
      figure(FIG_TEACHER_FORCING),
      { type: "paragraph", text: "Teacher forcing (Williams & Zipser, 1989) trains a decoder by feeding it the TRUE previous tokens instead of its own predictions. With a causal mask, a whole target sequence is trained in one forward pass: every position predicts the next token from the correct prefix. At inference there is no reference, so the model must feed back its own outputs, which is the generation loop of Module 08. This module explains the objectives but does not train anything." },
      { type: "check", questions: [{ question: "During teacher-forced training, what does the decoder receive as its previous token?", options: ["The correct token from the reference", "Its own previous prediction", "A random token", "Nothing"], answer: 0, explanation: "That is what makes one parallel forward pass possible." }] },
    ],
  },
  {
    id: "model-comparison",
    title: "BERT, GPT, LLaMA and T5",
    objective: "Compare the main families' architectures, objectives and sizes.",
    blocks: [
      {
        type: "table",
        caption: "Representative models (published configurations)",
        columns: ["Model", "Family", "Objective", "Notable choices"],
        rows: [
          ["BERT-base", "encoder-only, 12 layers, d 768", "masked LM (+ next-sentence prediction)", "Post-LN, GELU, learned positions"],
          ["GPT-2 small", "decoder-only, 12 layers, d 768", "next token", "Pre-LN, GELU, learned positions, tied head"],
          ["LLaMA", "decoder-only, 32–80 layers", "next token", "Pre-norm RMSNorm, SwiGLU, RoPE"],
          ["T5", "encoder–decoder", "span corruption, text-to-text", "relative position biases, no biases in layers"],
        ],
      },
      figure(FIG_SIZES),
      { type: "paragraph", text: `With the same block size, the embedding matrix is a large share of a small model: ${fmt(SIZE_ROWS[1]?.count.embeddings ?? 0)} of the GPT-2-small-like count's ${fmt(SIZE_ROWS[1]?.count.total ?? 0)} parameters. An encoder–decoder model pays for cross-attention in every decoder layer.` },
      { type: "related", items: [{ label: "Compare architectures side by side", href: `${LAB}#families`, kind: "experiment" }, { label: "Implement architecture tests and counts", href: `${COURSE}#testing`, kind: "implement" }] },
      { type: "check", questions: [{ question: "Which pairing is correct?", options: ["T5: encoder–decoder; GPT-2: decoder-only", "BERT: decoder-only; GPT-2: encoder-only", "LLaMA: encoder–decoder", "T5: encoder-only"], answer: 0, explanation: "See the table." }] },
    ],
  },
  {
    id: "choosing-architectures",
    title: "Choosing an architecture, and modern variations",
    objective: "Match tasks to families and recognise common variations of the masks and blocks.",
    blocks: [
      { type: "paragraph", text: "Encoder-only models suit tasks that read a whole input and output a label or an embedding. Encoder–decoder models suit transforming one text into another. Decoder-only models generate open-ended text and, at large scale, handle most tasks through prompting, which is why today's LLMs are almost all decoder-only." },
      figure(FIG_MODERN_MASKS),
      { type: "paragraph", text: "The variations are mostly masks and block details. A prefix LM makes a prompt bidirectional and the rest causal. Sliding-window attention limits each query to recent keys. Blocks swap LayerNorm for RMSNorm, GELU for SwiGLU, absolute positions for RoPE, and multi-head attention for grouped-query attention (Module 05). Later topics such as retrieval and agents build on these same decoder-only models." },
      { type: "check", questions: [{ question: "A product needs sentence embeddings for search over documents. Which family fits most directly?", options: ["Encoder-only", "Decoder-only", "Encoder–decoder", "None"], answer: 0, explanation: "A bidirectional encoder summarises the whole input." }] },
    ],
  },
];

const CHAPTERS: readonly LessonChapter[] = [
  { title: "The original architecture", sectionIds: ["original-transformer", "encoder-stack", "decoder-stack"] },
  { title: "Attention patterns", sectionIds: ["bidirectional-attention", "causal-attention", "cross-attention"] },
  { title: "Three families", sectionIds: ["encoder-only", "decoder-only", "encoder-decoder"] },
  { title: "Objectives and choices", sectionIds: ["training-objectives", "model-comparison", "choosing-architectures"] },
];

export const transformerArchitecturesLesson: Lesson = {
  moduleId: "transformer-architectures",
  sections: SECTIONS,
  chapters: CHAPTERS,
  summary: [
    "The original Transformer is an encoder–decoder: the encoder reads the source bidirectionally; each decoder layer has causal self-attention, cross-attention to the encoder output, and an FFN.",
    "Bidirectional masks block only padding; causal masks block every later key, so a decoder's output at i depends only on tokens 0 … i.",
    "Cross-attention takes queries from the decoder and keys and values from the encoder; its weights are [n_target × n_source].",
    "Encoder-only (BERT) models are trained with masked language modelling; decoder-only (GPT, LLaMA) with next-token prediction; encoder–decoder (T5) with conditional generation.",
    "A GPT-style block has no cross-attention: there is no encoder.",
    "Teacher forcing feeds the true previous tokens during training, so one causal forward pass trains every position.",
    "Modern variations change masks (prefix LM, sliding windows) and block details (RMSNorm, SwiGLU, RoPE, GQA), not the overall families.",
  ],
};
