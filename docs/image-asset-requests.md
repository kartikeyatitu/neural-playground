# Image asset requests (pending)

Raster artwork that would help **module identification**, not explanation. Every diagram that carries
numbers, equations, matrix shapes or technical labels stays programmatic (SVG/React), computed from
`lib/`. No image in this list may contain text, numbers, logos or real product names, because a
generated image cannot be checked for accuracy and cannot be translated or read by assistive
technology.

**Status:** none generated. This repository has no image-generation pipeline, and no external paid
service was used. Generate these separately, review them, then integrate them (see "Integration").

## Shared style (apply to every prompt)

- Original abstract scientific illustration; dark navy background close to `#0b1120`; restrained
  palette using the platform's semantic hues: slate (input), sky blue (attention), violet
  (feed-forward), teal (normalisation), amber (residual), rose (logits), emerald (output), orange
  (cache). One or two hues per image.
- Flat or softly lit geometric shapes, thin lines, generous negative space; calm, precise, editorial.
- **Avoid:** text, letters, digits, equations, logos, brand marks, robots, humanoid AI faces, brains,
  glowing neon, lens flares, heavy gradients, photorealism, clutter.
- Output: 1600 × 900 (16:9) master, exported as WebP (quality ≈ 80) and AVIF; target < 80 KB each at
  800 px wide. Must read clearly at 320 px wide.

## Requests

| ID | Module | Placement | Educational objective | Prompt (append the shared style) | Required elements | Alt text | Filename |
|---|---|---|---|---|---|---|---|
| `art-01-tokenization` | 01 Tokenization | Module header, Learn overview | Text is cut into reusable units | “A ribbon of abstract glyph-like marks (not real letters) being cut into short segments of varying length; identical segments reappear and are stacked into a small tidy shelf on the right.” | Continuous ribbon → segments; repeated identical segments; a shelf (vocabulary) | “A ribbon of marks cut into reusable pieces that are collected on a shelf.” | `public/art/module-01-tokenization.webp` |
| `art-02-embeddings` | 02 Embeddings | Module header | Tokens become points in a space where direction matters | “Small tiles each emit a thin arrow from a common origin into a sparse 3-D grid; some arrows point in similar directions and form loose clusters.” | Tiles → arrows from one origin; loose clusters; faint grid | “Tiles turning into arrows in a space, with similar arrows grouped together.” | `public/art/module-02-embeddings.webp` |
| `art-03-positional-encoding` | 03 Positional Encoding | Module header | Position is added by waves of different frequencies, or by rotation | “A row of identical tokens on a line; beneath them, stacked sine waves of increasing wavelength; on one side, a pair of arrows rotating by different angles around a circle.” | Identical tokens in order; 3–5 waves of different frequency; rotating arrow pair | “Identical tokens over waves of different frequencies, beside two rotating arrows.” | `public/art/module-03-positional-encoding.webp` |
| `art-04-self-attention` | 04 Self-Attention | Module header | Each token gathers information from others, weighted | “A row of nodes; from one highlighted node, curved lines of varying thickness reach every other node; a faint square grid of shaded cells sits behind.” | One query node; weighted curves to all nodes; heat-grid motif | “One token connected to every other token by lines of different strength.” | `public/art/module-04-self-attention.webp` |
| `art-05-multi-head-attention` | 05 Multi-Head Attention | Module header | Several attention patterns run in parallel and are recombined | “Four thin translucent layers, each with a different pattern of curved connections between the same row of nodes, merging into one strand at the bottom.” | Same nodes in every layer; 4 different patterns; recombination | “Four parallel layers of connections between the same tokens, merging into one.” | `public/art/module-05-multi-head-attention.webp` |
| `art-06-transformer-blocks` | 06 Transformer Blocks | Module header | Repeated blocks with a residual stream running through | “A vertical stream (a straight band) passes through a stack of identical rounded blocks; each block takes a branch off the stream and adds it back.” | Continuous straight stream; 3–4 identical blocks; branch-and-rejoin | “A straight stream passing through stacked blocks that branch off and rejoin it.” | `public/art/module-06-transformer-blocks.webp` |
| `art-07-transformer-architectures` | 07 Transformer Architectures | Module header | Three different stacks built from the same parts | “Three abstract towers side by side built from the same block shapes: one with two-way links inside, one with one-way links, one pair of towers joined by a bridge.” | Three distinct configurations; same building blocks; a bridge (cross-attention) | “Three towers built from the same blocks, one pair joined by a bridge.” | `public/art/module-07-transformer-architectures.webp` |
| `art-08-llm-inference` | 08 LLM Inference | Module header | Tokens are produced one at a time and fed back | “A row of tiles growing to the right one tile at a time; a looping arrow carries the newest tile back to the start of the row; a small stack of cards (a cache) grows beneath.” | Growing sequence; feedback loop; growing cache stack | “A row of tiles growing one at a time, with each new tile fed back in.” | `public/art/module-08-llm-inference.webp` |

## Integration (when the assets exist)

1. Review each image: no text, digits or logos; recognisable at 320 px; consistent palette.
2. Place files under `public/art/` with the filenames above; keep each under 80 KB.
3. Render with `next/image` (fixed `width`/`height` to avoid layout shift, `sizes` set, not `priority`)
   in the module header at a modest height (≈ 160–200 px on desktop, hidden or ≤ 120 px on mobile),
   so it identifies the module without pushing the lesson down.
4. Use the alt text above. If an image is purely decorative in a given placement, use `alt=""`.
5. Re-run the layout check and the browser QA at 1440 / 834 / 390 px.
