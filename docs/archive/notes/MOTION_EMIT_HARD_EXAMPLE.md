# Hard example: geometric motion → decoder

Concrete sample from `experiment_motion_emit_train.py` (seed=0).

## Shapes (do the math with these)

| Symbol | Meaning | Shape |
|--------|---------|-------|
| \(c,s\) | cabinet, slot | scalars; \(a=c\cdot S+s\) |
| \(S\) | n_slots | **16** |
| \(C\) | n_cabinets | **256** |
| \(a\) | address | \(0 \ldots 4095\) (**4096** ids) |
| \(\mu_c\) | cabinet basis | \(\mathbb{R}^{d}\), \(d=64\) |
| \(\sigma_s\) | slot basis | \(\mathbb{R}^{d}\) |
| \(x_t\) | compose idea now | \(\mathbb{R}^{64}\) = \(\mu_c+\sigma_s+\varepsilon\) |
| \(W\) | walk map (this walk_id=2) | \(\mathbb{R}^{64\times 64}\) |
| \(y_t\) | next idea gold | \(\mathbb{R}^{64}\) = normalize\((W x_t)\) in our setup |
| \(\hat y_t\) | middle prediction | \(\mathbb{R}^{64}\) |
| emit | decoder | \(\hat y \mapsto\) logits over **4096** addresses → argmax → word |

## This sample

1. **Surface now:** `links`  
2. **Address now:** \(a_t=2092\) ⇒ \((c,s)=(130,12)\)  
3. **Idea now:** \(x_t\in\mathbb{R}^{64}\), \(\|x_t\|\approx1.2224\)  
   first 8 dims: `['-0.2949', '-0.0531', '0.1854', '0.0212', '0.1479', '-0.0362', '-0.0590', '-0.3163']`

4. **Walk:** id=2, \(W\in\mathbb{R}^{64\times64}\)  
   first row, first 8: `['0.1867', '0.0802', '0.0927', '0.1920', '0.0523', '-0.0048', '0.0364', '0.0468']`

5. **Next idea (gold):** \(y_t = \mathrm{normalize}(W x_t)\), \(\|y_t\|\approx1.0000\)  
   first 8: `['-0.0399', '0.1474', '0.0585', '0.0997', '-0.0058', '0.0006', '0.0952', '-0.1287']`

6. **Middle output:** \(\hat y_t\), \(\cos(\hat y,y)\approx0.8791\)  
   first 8: `['-0.0001', '0.0851', '-0.0044', '0.0608', '0.0551', '-0.0050', '0.0634', '-0.1245']`

7. **Decoder on gold \(y\):** addr=4081 → **`<addr4081>`**  
   (gold next addr=4081 → `<addr4081>`, \((c,s)=(255,1)\))

8. **Decoder on \(\hat y\):** addr=4091 → **`ends`**

## Pipeline equation

\[
x_t = \mu_{c} + \sigma_{s} + \varepsilon
\qquad
y_t = \frac{W x_t}{\|W x_t\|}
\qquad
\hat y_t = f_\theta(x_t)
\qquad
\hat a_{t+1} = \arg\max_a \mathrm{emit}(\hat y_t)_a
\qquad
\hat w = \mathrm{lexicon}(\hat a)
\]

Emitter is trained so \(\mathrm{emit}(y_t) \approx a_{\mathrm{NN}(y_t)}\); at inference we feed \(\hat y_t\).

## Important for the whiteboard

\(y = \mathrm{normalize}(Wx)\) is **continuous**. Nearest lattice address of \(y\) need not have an English surface yet — here gold next addr `4081` decodes as `<addr4081>` (empty drawer). That is expected: motion is in idea space; lexicon is optional labeling of addresses.

Verified metrics (`MOTION_EMIT_VERIFIED`):
- middle cos ≈ **0.87**, emit on gold \(y\) ≈ **0.66**
- emit on \(\hat y\) ≈ **0.38** (tracks middle; not as good as gold \(y\))
- emit from raw \(x\) ≈ **0.04**; zero/shuffle \(\hat y\) ≈ **0**
