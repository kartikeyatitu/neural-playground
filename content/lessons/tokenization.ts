import { FIG_BPE_TRAINING, FIG_BYTES, FIG_GRANULARITY, FIG_PADDING, FIG_VOCABULARY_SIZE, FIG_WORDPIECE } from "../tokenization/lesson-figures";
import type { Lesson, LessonBlock } from "./types";

const figure = (f: Extract<LessonBlock, { type: "tokenization" }>["figure"]): LessonBlock => ({ type: "tokenization", figure: f });
const LAB = "/learn/tokenization/experiment";
const COURSE = "/learn/tokenization/implement";

/**
 * Learn content for Module 01: Tokenization.
 * Token IDs in examples are illustrative (from a made-up vocabulary), and the
 * captions say so. Splits are plausible, not the output of any specific tokenizer.
 */
export const tokenizationLesson: Lesson = {
  moduleId: "tokenization",
  sections: [
    {
      id: "why-tokenization",
      title: "Why language models need tokenization",
      blocks: [
        {
          type: "paragraph",
          text: "A neural network computes with numbers, not letters. So before a language model can work with a sentence, a tokenizer turns the text into a sequence of integers called token IDs. The next section follows those IDs into the model.",
        },
        {
          type: "paragraph",
          text: "Inside the model, each token ID selects one row of an embedding table, so the set of possible IDs has to be fixed in advance. The tokenizer's job is to describe any input text using only units from that fixed set. There are several ways to choose those units, and each is a trade-off.",
        },
        {
          type: "table",
          caption: "Three ways to split text into units",
          columns: ["Approach", "Example: “unhappiness”", "Strength", "Weakness"],
          rows: [
            [
              "Character-level",
              "u · n · h · a · p · p · i · n · e · s · s",
              "Tiny vocabulary, and any word can be spelled out",
              "Very long sequences, and each unit carries little meaning",
            ],
            [
              "Word-level",
              "unhappiness",
              "Short sequences, and each unit carries meaning",
              "Huge vocabulary, and words never seen in training become unknown",
            ],
            [
              "Subword-level",
              "un · happiness (one possible split)",
              "Common words stay whole, and rare words split into reusable pieces",
              "Splits are learned from data and are not always intuitive",
            ],
          ],
        },
        figure(FIG_GRANULARITY),
        {
          type: "paragraph",
          text: "Sequence length matters. Attention compares every token with every other token, so its cost grows roughly with the square of the sequence length, and every model has a maximum context length measured in tokens. Most modern language models therefore use subword tokenization as the middle ground.",
        },
        {
          type: "callout",
          tone: "note",
          title: "Tokenizers differ between models",
          text: "There is no single universal tokenizer. Each model family ships its own, with its own algorithm, vocabulary and rules, and a model only understands token IDs produced by the tokenizer it was trained with.",
        },
        {
          type: "check",
          questions: [
            {
              question: "A word-level vocabulary meets a word it never saw in training. What happens?",
              options: ["It is split into smaller known pieces", "It becomes the unknown token, and its content is lost", "The vocabulary grows to include it", "It is spelled out byte by byte"],
              answer: 1,
              explanation: "A word-level tokenizer can only output whole words it knows; anything else becomes [UNK]. Subword tokenizers spell unseen words from smaller pieces instead.",
            },
          ],
        },
      ],
    },
    {
      id: "text-tokens-ids",
      title: "Text, tokens and token IDs",
      blocks: [
        {
          type: "definitions",
          items: [
            {
              term: "Text",
              definition: "The raw input: a sequence of Unicode characters, such as a sentence typed by a user.",
            },
            {
              term: "Token",
              definition: "One unit from the tokenizer's vocabulary. Depending on the tokenizer, a token can be a whole word, part of a word, a single character, a punctuation mark or even a single byte.",
            },
            {
              term: "Token ID",
              definition: "The integer that identifies a token in the vocabulary. It is the tokenizer's output and the model's input.",
            },
          ],
        },
        {
          type: "paragraph",
          text: "Encoding turns text into token IDs. Decoding is the reverse: look up the token for each ID and join the pieces back into text.",
        },
        {
          type: "tokens",
          caption: "One sentence, encoded",
          source: "The cat sat on the mat.",
          pieces: [
            { text: "The", id: 17 },
            { text: " cat", id: 942 },
            { text: " sat", id: 1305 },
            { text: " on", id: 58 },
            { text: " the", id: 9 },
            { text: " mat", id: 2210 },
            { text: ".", id: 4 },
          ],
          note: "IDs are illustrative, from a made-up vocabulary. Real IDs depend entirely on the tokenizer.",
        },
        {
          type: "paragraph",
          text: "Two details surprise many people. Many tokenizers attach a space to the start of the following word, so ` cat` (with a leading space) and `cat` can be different tokens. And capitalisation matters: `The` and ` the` above have different IDs.",
        },
        {
          type: "flow",
          caption: "What happens to token IDs inside the model",
          steps: [
            { label: "Raw text", kind: "data", detail: "“The cat”" },
            { label: "Tokenizer", kind: "process" },
            { label: "Token IDs", kind: "data", detail: "17, 942" },
            { label: "Embedding lookup", kind: "process" },
            { label: "Vectors", kind: "data", detail: "one per token" },
            { label: "Transformer", kind: "process" },
          ],
          note: "IDs are illustrative, from the made-up vocabulary above.",
        },
        {
          type: "paragraph",
          text: "Token IDs are identifiers, not quantities: ID 942 is not “more” than ID 9, and the numbers mean nothing on their own. The model's first step, the embedding layer, looks up a learned vector for each ID, much like reading row 942 of a large table. From then on, the Transformer computes with those vectors, not with the integer IDs. How those vectors come to capture meaning is the subject of the next module, Embeddings.",
        },
        {
          type: "callout",
          tone: "note",
          title: "Why token counts matter",
          text: "Because tokens are not words, context limits and API usage are measured in tokens. In English, a common word is often a single token, while rare or long words take several. The ratio varies a lot between languages and tokenizers.",
        },
        {
          type: "check",
          questions: [
            {
              question: "Token ID 942 and token ID 9 are…",
              options: ["identifiers: 942 is not “more” than 9", "quantities: 942 carries more meaning than 9", "frequencies: 942 is rarer than 9", "positions: 942 comes later in the sentence"],
              answer: 0,
              explanation: "An ID only selects a row of the embedding table. Its size means nothing on its own.",
            },
          ],
        },
      ],
    },
    {
      id: "vocabulary",
      title: "How a vocabulary works",
      blocks: [
        {
          type: "paragraph",
          text: "A vocabulary is the fixed list of every token a tokenizer can produce, each paired with its ID. It is built once from a large training corpus, before the model is trained, and then frozen. The model's embedding table has one row per vocabulary entry, and in models that generate text, the output layer scores every entry when predicting the next token.",
        },
        {
          type: "list",
          items: [
            "A larger vocabulary encodes text in fewer tokens, so more text fits into the model's context.",
            "But every extra entry adds a row to the embedding table and an output to the prediction layer, and rare entries are seen less often during training.",
            "Real vocabularies range from tens of thousands of entries to a few hundred thousand. GPT-2, for example, has 50,257.",
          ],
        },
        figure(FIG_VOCABULARY_SIZE),
        {
          type: "paragraph",
          text: "The tokenizer and the model are a matched pair. Swapping in a different tokenizer would map the same text to different IDs, and the model's learned embeddings would no longer line up with them.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "Words the vocabulary has never seen",
          text: "A word-level vocabulary has to replace an unseen word with a special unknown token, losing the word entirely. Subword tokenizers instead split it into smaller known pieces, as long as its characters are in the vocabulary. Byte-level tokenizers go one step further: they can always fall back to individual bytes, so any input can be represented.",
        },
        { type: "related", items: [{ label: "Browse a vocabulary and compare token counts", href: LAB, kind: "experiment" }, { label: "Implement a vocabulary", href: `${COURSE}#vocabulary`, kind: "implement" }] },
        {
          type: "check",
          questions: [
            {
              question: "Doubling a BPE tokenizer's vocabulary usually…",
              options: ["lengthens sequences, because pieces get smaller", "has no effect on sequence length", "shortens sequences, but adds embedding rows and output logits", "removes the need for an unknown token"],
              answer: 2,
              explanation: "More merges mean longer pieces, so fewer tokens per text; each new entry costs a row in the embedding table and an output in the prediction layer.",
            },
          ],
        },
      ],
    },
    {
      id: "special-tokens",
      title: "Special tokens",
      blocks: [
        {
          type: "paragraph",
          text: "Besides ordinary pieces of text, vocabularies reserve a few special tokens that give the model structural signals. They are normally not produced by splitting ordinary text; instead, the tokenizer or the surrounding code inserts them where they belong.",
        },
        {
          type: "table",
          caption: "Common kinds of special token",
          columns: ["Purpose", "Typical examples", "What it signals"],
          rows: [
            [
              "Start or end of a sequence",
              "`<s>`, `</s>`, `<|endoftext|>`",
              "Where a text begins or ends, so the model also learns when to stop generating",
            ],
            [
              "Padding",
              "`<pad>`, `[PAD]`",
              "Filler that makes sequences in a batch the same length; masked out so the model ignores it",
            ],
            [
              "Unknown",
              "`<unk>`, `[UNK]`",
              "An input piece that is not in the vocabulary (rarely needed by byte-level tokenizers)",
            ],
            [
              "Classification and separation",
              "`[CLS]`, `[SEP]`",
              "In BERT-style models, a position that summarises the input, and the boundary between two text segments",
            ],
            [
              "Masking",
              "`[MASK]`",
              "A hidden position the model must predict during masked-language-model training",
            ],
            [
              "Chat structure",
              "Role and turn markers",
              "In chat models, where system, user and assistant messages start and end",
            ],
          ],
        },
        figure(FIG_PADDING),
        {
          type: "callout",
          tone: "note",
          title: "Names are not standard",
          text: "The exact special tokens, their spellings and their IDs differ from model to model. Always check the tokenizer that ships with the model you are using.",
        },
        {
          type: "paragraph",
          text: "A special token's spelling can still appear as ordinary characters in input text, for example someone typing `<|endoftext|>` in a message. Whether the tokenizer treats that string as the special token or as plain text depends on the tokenizer and how it is configured.",
        },
        {
          type: "paragraph",
          text: "Because special tokens carry structure, applications should decide deliberately how special-token strings in user input are handled, typically by treating them as plain text. Otherwise a user might, for example, fake the end of a message.",
        },
        { type: "related", items: [{ label: "Implement special tokens", href: `${COURSE}#special-tokens`, kind: "implement" }] },
        {
          type: "check",
          questions: [
            {
              question: "Why does the attention mask hold 0 at padding positions?",
              options: ["Padding tokens have ID 0", "So attention ignores filler that was added only to equalise lengths", "To mark the end of the sentence", "So the model predicts the padding"],
              answer: 1,
              explanation: "Padding exists only to make a batch rectangular. A 0 in the mask stops real tokens from attending to it. (In this toy vocabulary [PAD] happens to be ID 0, but the mask, not the ID, is what hides it.)",
            },
          ],
        },
      ],
    },
    {
      id: "byte-pair-encoding",
      title: "Byte Pair Encoding (BPE)",
      blocks: [
        {
          type: "paragraph",
          text: "Byte Pair Encoding is one of the most widely used ways to learn a subword vocabulary. It began as a data-compression technique and was adapted for neural machine translation in 2016. The idea is simple: start from single characters and repeatedly glue together the pair of neighbouring symbols that appears most often.",
        },
        {
          type: "list",
          ordered: true,
          items: [
            "Split every word in the training corpus into base symbols, such as characters.",
            "Count how often each pair of adjacent symbols occurs, weighted by how often each word appears.",
            "Merge the most frequent pair into a new symbol, add it to the vocabulary and record the merge rule.",
            "Repeat until the vocabulary reaches its target size.",
          ],
        },
        {
          type: "paragraph",
          text: "A tiny worked example: the corpus contains five words with these counts: `hug` ×10, `pug` ×5, `pun` ×12, `bun` ×4 and `hugs` ×5. The starting vocabulary is the seven characters `b`, `g`, `h`, `n`, `p`, `s` and `u`.",
        },
        figure(FIG_BPE_TRAINING),
        {
          type: "paragraph",
          text: "In step 1, `u` + `g` appears in `hug`, `pug` and `hugs`, so its count is 10 + 5 + 5 = 20. To encode a new word, split it into base symbols and apply the learned merges in the order they were learned. With these three merges, `bug` becomes `b` + `ug`, and `hugs` becomes `hug` + `s`.",
        },
        {
          type: "callout",
          tone: "caution",
          title: "The limits of a character vocabulary",
          text: "The word `mug` contains `m`, which is not in this toy vocabulary, so it cannot be fully encoded and would need an unknown token. Byte-level BPE, used by GPT-2 and many later models, avoids this by starting from the 256 possible byte values instead of characters, so any text can be encoded.",
        },
        figure(FIG_BYTES),
        {
          type: "paragraph",
          text: "BPE is one common approach, not the only one. WordPiece, used by BERT, also merges pairs but chooses them by how much they improve a likelihood score rather than by raw frequency. The Unigram method, available in the SentencePiece library and used by models such as T5, starts from a large vocabulary and removes the least useful pieces. Different methods can split the same text differently.",
        },
        {
          type: "paragraph",
          text: "WordPiece also differs at encoding time. Instead of replaying merges, BERT's tokenizer takes the longest piece of the word that is in the vocabulary, then continues from where it stopped, marking continuation pieces with `##`. If no piece matches at some point, the whole word becomes `[UNK]`.",
        },
        figure(FIG_WORDPIECE),
        { type: "related", items: [{ label: "Step through BPE, WordPiece and Unigram on your own text", href: LAB, kind: "experiment" }, { label: "Implement BPE training", href: `${COURSE}#bpe-training`, kind: "implement" }, { label: "Implement WordPiece", href: `${COURSE}#wordpiece`, kind: "implement" }] },
        {
          type: "check",
          questions: [
            {
              question: "In BPE training, which pair is merged next?",
              options: ["The pair that appears in the most distinct words", "The adjacent pair with the highest count, weighting each word by its frequency", "The longest pair", "The pair whose merge improves a likelihood score most"],
              answer: 1,
              explanation: "Classic BPE counts adjacent pairs across the corpus, each word counted as often as it occurs. Choosing by likelihood improvement is WordPiece's training rule.",
            },
            {
              question: "How many UTF-8 bytes does the emoji 🙂 take?",
              options: ["1", "2", "3", "4"],
              answer: 3,
              explanation: "Characters outside the Basic Multilingual Plane take four bytes: one lead byte and three continuation bytes.",
            },
          ],
        },
      ],
    },
    {
      id: "tokenization-pipeline",
      title: "Putting it together: from text to token IDs",
      blocks: [
        {
          type: "paragraph",
          text: "A complete tokenizer wraps the subword algorithm in a few extra steps. Which steps run, and exactly how, depends on the tokenizer.",
        },
        {
          type: "pipeline",
          caption: "How one sentence becomes model input",
          source: "Tokenizers split text.",
          steps: [
            {
              title: "Raw text",
              description: "The input exactly as written.",
              output: { kind: "text", value: "Tokenizers split text." },
            },
            {
              title: "Normalisation",
              description: "Optional clean-up, such as Unicode normalisation or lowercasing. Many modern tokenizers, including byte-level BPE, change little or nothing here.",
              output: { kind: "text", value: "Tokenizers split text." },
            },
            {
              title: "Pre-tokenisation",
              description: "Split the text into word-like chunks, usually at spaces and punctuation. Here each space stays attached to the word after it.",
              output: {
                kind: "pieces",
                pieces: [{ text: "Tokenizers" }, { text: " split" }, { text: " text" }, { text: "." }],
              },
            },
            {
              title: "Subword segmentation",
              description: "Apply the learned merges, for example BPE, inside each chunk. Common chunks stay whole; rarer ones split into pieces.",
              output: {
                kind: "pieces",
                pieces: [
                  { text: "Token" },
                  { text: "izers" },
                  { text: " split" },
                  { text: " text" },
                  { text: "." },
                ],
              },
            },
            {
              title: "Vocabulary lookup",
              description: "Replace each token with its ID from the vocabulary.",
              output: {
                kind: "pieces",
                pieces: [
                  { text: "Token", id: 3071 },
                  { text: "izers", id: 5524 },
                  { text: " split", id: 1876 },
                  { text: " text", id: 412 },
                  { text: ".", id: 4 },
                ],
              },
            },
            {
              title: "Special tokens (if any)",
              description: "Some setups add structural markers, such as a start-of-sequence token. Others add none by default; GPT-2's tokenizer, for example, adds no start-of-sequence token. It depends on the model and the tokenizer's settings.",
              output: {
                kind: "pieces",
                pieces: [
                  { text: "<bos>", id: 1, special: true },
                  { text: "Token", id: 3071 },
                  { text: "izers", id: 5524 },
                  { text: " split", id: 1876 },
                  { text: " text", id: 412 },
                  { text: ".", id: 4 },
                ],
              },
            },
          ],
          note: "The split and the IDs are illustrative. A real tokenizer may split this sentence differently.",
        },
        {
          type: "paragraph",
          text: "Decoding runs the pipeline backwards: IDs become tokens, special tokens are usually dropped, and the pieces are joined back into text.",
        },
        { type: "related", items: [{ label: "Run the full pipeline on your own text", href: LAB, kind: "experiment" }, { label: "Implement encoding and decoding", href: `${COURSE}#encoding-decoding`, kind: "implement" }] },
        {
          type: "check",
          questions: [
            {
              question: "Which step replaces each token with an integer?",
              options: ["Normalisation", "Pre-tokenisation", "Subword segmentation", "Vocabulary lookup"],
              answer: 3,
              explanation: "Segmentation decides the pieces; vocabulary lookup turns each piece into its ID.",
            },
          ],
        },
      ],
    },
  ],
  summary: [
    "A tokenizer turns text into integer token IDs. The model's embedding layer then turns each ID into a vector, and the Transformer computes with those vectors.",
    "A token can be a word, part of a word, a character or a byte, depending on the tokenizer.",
    "A vocabulary is a fixed, learned list of tokens, and a model only works with the tokenizer it was trained with.",
    "Special tokens mark structure, such as the start and end of a sequence or padding. Their names, and whether their spellings are recognised in input text, depend on the tokenizer.",
    "BPE learns a subword vocabulary by repeatedly merging the most frequent adjacent pair of symbols. It is one common approach; WordPiece and Unigram are others.",
    "A complete tokenizer may also normalise text, pre-tokenise it and add special tokens around the subword step.",
  ],
};
