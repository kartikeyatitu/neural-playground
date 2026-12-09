/** Example inputs for the Tokenization Visual Lab. Each one highlights a different behaviour. */

export interface LabPreset {
  id: string;
  label: string;
  /** What the example is good for, shown as the button's description. */
  focus: string;
  text: string;
}

export const LAB_PRESETS: readonly LabPreset[] = [
  {
    id: "english",
    label: "English sentence",
    focus: "Whole words and subwords",
    text: "The transformer reads tokens, not words.",
  },
  {
    id: "punctuation",
    label: "Punctuation",
    focus: "Dots, dashes and symbols",
    text: "Wait... what?! Tokens—and punctuation—matter.",
  },
  {
    id: "numbers",
    label: "Numbers",
    focus: "Digits and number groups",
    text: "In 2024, GPT-4 processed 128,000 tokens.",
  },
  {
    id: "repeated",
    label: "Repeated words",
    focus: "Shared subword pieces",
    text: "token tokens tokenizer tokenization tokenized",
  },
  {
    id: "code",
    label: "Code",
    focus: "Indentation and symbols",
    text: "def tokenize(text):\n    return text.split()",
  },
  {
    id: "hindi",
    label: "Hindi",
    focus: "Multi-byte characters",
    text: "नमस्ते दुनिया। यह एक वाक्य है।",
  },
  {
    id: "emoji",
    label: "Emoji",
    focus: "Multi-code-point emoji",
    text: "Hello 👋🏽 world 🇮🇳!",
  },
  {
    id: "unicode",
    label: "Unicode edge cases",
    focus: "Look-alike characters",
    // "café" twice: once precomposed (U+00E9), once as e + combining accent (U+0301).
    text: "café cafe\u0301 ﬁne 👨‍👩‍👧",
  },
  {
    id: "mixed",
    label: "Mixed languages",
    focus: "English, Hindi and emoji",
    text: "Hello दुनिया! Tokens are fun 🚀",
  },
];

export const DEFAULT_PRESET: LabPreset = LAB_PRESETS[0] ?? {
  id: "english",
  label: "English sentence",
  focus: "Whole words and subwords",
  text: "The transformer reads tokens, not words.",
};

export const MAX_INPUT_LENGTH = 500;
