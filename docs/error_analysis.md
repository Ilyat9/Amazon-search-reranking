# Open-Text Error Analysis (`val`, 45 Queries)

All examples below are taken strictly from the held-out `val` split (`4,178` queries; never from `test`) under the Amazon ESCI `Apache-2.0` license. We inspected the top 15 queries where **Fine-tuned MiniLM** beat **LightGBM LambdaRank**, the top 15 where **LightGBM** beat **MiniLM**, and 15 queries where **both models failed** (`NDCG@10 < 0.65`).

---

## 1. Where Fine-Tuned MiniLM Beats LightGBM (`CE >> LGBM`)

The 15 extreme queries where the Cross-Encoder beat LightGBM suggest four recurring qualitative patterns where semantic matching helps over bag-of-words / BM25 features (hypotheses rather than formal attribution of the full `+0.0500` gap):

1. **Negation handling (`not ...`):**
   - `Q[103386]` **`"tire pressure gauge not digital"`** (`n=40`) — LGBM: `0.071` | CE: `1.000`
   - LGBM top-1: `S` — *Koto **Digital** Tire Pressure Gauge* (rewarded lexical match on `"digital"`).
   - CE top-1: `E` — *VONDIOR Tire Pressure Gauge (0–100 PSI) Heavy Duty, Large 2-Inch Dial*.
2. **Natural-language / conversational intent (no exact product nouns):**
   - `Q[5745]` **`"One that's fast, reliable and has a good processor. I'd ideally like it to be light-weight too so that I can easily transport it."`** (`n=27`) — LGBM: `0.000` | CE: `1.000`
   - LGBM top-1: `I` — *I Paused My Game to Be Here Funny T-Shirt*.
   - CE top-1: `E` — *Acer Aspire 5 Slim Laptop, 15.6" Full HD IPS, AMD Ryzen 3*.
3. **Separating core products (`E`) from accessories / spare parts (`C`):**
   - `Q[98373]` **`"stove gas oven"`** (`n=16`) — LGBM: `0.044` | CE: `1.000`
     - LGBM top-1: `C` — *Supplying Demand Replacement Igniter for Gas Oven* (high keyword overlap).
     - CE top-1: `E` — *SAMSUNG NX58H9500WS Slide-In Gas Range with 5 Sealed Burners*.
   - `Q[24619]` **`"chairs for bedroom under 25 dollars"`** (`n=16`) — LGBM: `0.069` | CE: `0.973`
     - LGBM top-1: `C` — *Eanpet Faux Fur Chair Cushion Pad*.
     - CE top-1: `E` — *Intex Empire Inflatable Chair*.
4. **Entity/context disambiguation:**
   - `Q[56141]` **`"john deere toddler bed"`** (`n=16`) — LGBM: `0.000` | CE: `0.963`
     - LGBM top-1: `I` — *John Deere Toddler Kids Boys Short Sleeve Tee* (matched brand + `"toddler"`).
     - CE top-1: `E` — *Tractor Fitted Crib Sheet displaying John Deere Tractors*.

---

## 2. Where LightGBM Beats Fine-Tuned MiniLM (`LGBM >> CE`)

On the 15 extreme queries where LightGBM beat MiniLM, a clear qualitative hypothesis emerges for why blending `15%` LGBM into MiniLM gives a small positive lift (`+0.0029 NDCG@10` on `test`, `95% CI [+0.0018, +0.0041]`): **severe typos, concatenated brand names, and exact subword matches** where WordPiece tokenization fragments the query:

1. **Heavy misspellings rescued by `char_cos_z` (character 3–4gram TF-IDF, #1 feature by both SHAP and permutation importance):**
   - `Q[56306]` **`"jordans farrarri"`** (`n=16`) — LGBM: `0.958` | CE: `0.158`
     - CE top-1: `I` — *Beauty and the Billionaire: A Dirty Fairy Tale* (WordPiece mis-segmented `"farrarri"` near `"fairy"`).
     - LGBM top-1: `E` — *Air Jordan 14 Retro "Ferrari" - 654459 670*.
   - `Q[51076]` **`"homplus"`** (`n=36`) — LGBM: `1.000` | CE: `0.226`
     - CE top-1: `I` — *HOMCOM 72" Traditional Freestanding Kitchen Pantry Cabinet*.
     - LGBM top-1: `E` — *PIC Home Plus Ant Killer Child Resistant*.
   - `Q[78664]` **`"pelton treadmill"`** (`n=16`) — LGBM: `1.000` | CE: `0.236`
     - CE top-1: `S` — *JOROTO Folding Treadmill* (missed typo `"pelton"` → `"Peloton"`).
     - LGBM top-1: `E` — *Protective Cover for Peloton Treadmill*.
2. **Exact rare-term & model matching:**
   - `Q[72722]` **`"needlework"`** (`n=16`) — LGBM: `0.881` | CE: `0.027`
     - CE top-1: `C` — *50pcs Big Eye Needles*.
     - LGBM top-1: `E` — *DMC StitchBow Needlework Travel Bag*.
   - `Q[63287]` **`"logitech bar"`** (`n=16`) — LGBM: `0.964` | CE: `0.288`
     - CE top-1: `I` — *Logitech Combo Touch iPad Keyboard Case*.
     - LGBM top-1: `E` — *Logitech Z205 Portable Computer Speaker*.

---

## 3. Joint Failure Modes (`BOTH FAIL`)

Inspecting queries where both models scored near `0.0` exposes three structural limits of text-only reranking on ESCI:

1. **Label noise / missing catalog context (irreducible text ceiling):**
   - `Q[102133]` **`"the late show with stephen colbert logo apron - with pockets"`** — both models rank actual aprons (`I`) above the `E`-labeled item titled `"9/4/19 (Vice President Joe Biden, Pixie)"` (an unrelated/misaligned video catalog entry).
   - `Q[74121]` **`"no us without you la wishlist"`** — charity wishlist query where the `E` item (*Paper Mate Flair Felt Tip Pens*) has zero lexical or semantic connection to the query string.
   - `Q[298]` **`"-18 x do not watch"`** — malformed query where *Beats Solo3 Headphones* is labeled `E`.
2. **Combined numeric + negation constraints:**
   - `Q[432]` **`"0.35hppump without pre-filter"`** (`n=40`) — both models rank replacement filters (`I`) above *Superior Pump 1/4 HP Utility Pump* (`E`), struggling with fused units (`"0.35hppump"`) plus `"without"`.
3. **Keyword-stuffed novelty merchandise vs terse true category titles:**
   - `Q[95473]` **`"snowmobile apparel mens"`** (`n=16`) — both models rank a novelty T-shirt (*"Funny Snowmobile Gift Apparel"*, `I`) above *Castle X Men's Platform Jacket* (`E`), because the genuine jacket title relies on brand knowledge (`Castle X`) rather than repeating `"snowmobile apparel"`.

---

## 4. Actionable Next Steps (If Extending Beyond Portfolio Scope)
- Add a lightweight spell-normalization / query-rewrite pass before the Cross-Encoder to close the `"jordans farrarri"` / `"homplus"` typo gap without needing LGBM rescue.
- Incorporate structured catalog taxonomy (`category` / browse node) or image/brand embeddings to separate genuine category items (`Castle X Platform Jacket`) from keyword-stuffed novelty T-shirts.
