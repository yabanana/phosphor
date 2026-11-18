# F16 research: order-independent transparency algorithms (primary sources)

Status: IN PROGRESS (sections are filled as sources are read; see "Open items" at the end).

Conventions used in this file:

- Every claim is followed by its source (URL/DOI, and section/page when it could be located).
- `UNVERIFIED` marks anything that could not be confirmed by reading the primary source itself.
- `[own derivation]` marks arithmetic or reasoning done here, not stated in a paper.
- Quotes are verbatim from the PDF text layer (line breaks and hyphenation removed).
- No builds or measurements were run for this document. Nothing was saved to disk except this file.

## 0. Source access log (what was actually read)

| Key | Document | Copy that was read | Access |
|---|---|---|---|
| MLAB | Salvi, Vaidyanathan, *Multi-Layer Alpha Blending*, I3D 2014, pp. 151-158, DOI 10.1145/2556700.2556705 | Authors' Intel-hosted **preprint** `i3d14-mlab-preprint.pdf`, Wayback capture 2021-11-15: `https://web.archive.org/web/20211115083532/https://www.intel.com/content/dam/develop/external/us/en/documents/i3d14-mlab-preprint.pdf` (8 pages, full text read) | The ACM version of record (dl.acm.org) is behind a bot check and was NOT read; preprint-vs-record differences are UNVERIFIED. Bibliographic data confirmed through Crossref (`https://api.crossref.org/works/10.1145/2556700.2556705`: title, both authors, pages 151-158, I3D '14, San Francisco, 2014-03-14). The preprint link was published by the authors on Intel's article page (Wayback `https://web.archive.org/web/20160527015953/https://software.intel.com/en-us/articles/multi-layer-alpha-blending`, "Submitted by Marco Salvi (Intel), Karthik Vaidyanathan (Intel) on January 8, 2014 ... Conference: Symposium on Interactive 3D Graphics and Games (I3D 2014)"). |
| AT | Salvi, Montgomery, Lefohn, *Adaptive Transparency*, HPG 2011, pp. 119-126, DOI 10.1145/2018323.2018342 | Intel-hosted authors' PDF `37944-adaptive_transparency_hpg11.pdf`, Wayback capture 2014-02-20: `https://web.archive.org/web/20140220201349/http://software.intel.com/sites/default/files/m/1/2/a/5/7/37944-adaptive_transparency_hpg11.pdf` (8 pages, full text read) | Current Intel URL `https://www.intel.com/content/dam/develop/external/us/en/documents/37944-adaptive-transparency-hpg11.pdf` exists but is larger than the fetch limit / returns 403 to a plain client. DOI and pages are taken from the reference list of the MBOIT paper (below), not from ACM directly. |
| MBOIT | Münstermann, Krumpen, Klein, Peters, *Moment-Based Order-Independent Transparency*, Proc. ACM Comput. Graph. Interact. Tech. 1(1), Article 7, May 2018, 20 pages, DOI 10.1145/3203206 | Author's version, `https://cg.ivd.kit.edu/publications/2018/mboit/Muenstermann2018-MBOIT.pdf` (20 pages, full text read; same file is linked from `https://momentsingraphics.de/I3D2018.html`) | Author's version: "The definitive Version of Record was published in Proceedings of the ACM on Computer Graphics and Interactive Techniques, https://doi.org/10.1145/3203206" (p. 7:1 footer). |

| WBOIT | McGuire, Bavoil, *Weighted Blended Order-Independent Transparency*, JCGT 2(2), pp. 122-141, 2013 | Journal PDF `https://jcgt.org/published/0002/02/09/paper.pdf` (20 pages, full text read) | Published 2013-12-19; "The authors updated this PDF for JCGT on 2014-03-09 to correct typos in equations 7-10, which in their originally published form incorrectly added the coverage term instead of scaling by it" (p. 141). |
| PHENOM | McGuire, Mara, *A Phenomenological Scattering Model for Order-Independent Transparency*, I3D 2016, DOI 10.1145/2856400.2856418 | Author-hosted PDF `https://casual-effects.com/research/McGuire2016Transparency/McGuire2016Transparency.pdf` (selected passages read: §3-§5, §7) | The TVCG 2017 extended version ("Phenomenological Transparency", DOI 10.1109/TVCG.2017.2656082) was NOT read. |
| WAVELET | Aizenshtein, Smal, McGuire, *Wavelet Transparency*, arXiv:2201.00094v1, 2022 | `https://arxiv.org/abs/2201.00094` (PDF `https://arxiv.org/pdf/2201.00094`; §1, §2, §4-§5 read) | arXiv preprint; no peer-reviewed venue was verified. |
| WYMAN | Wyman, *Exploring and Expanding the Continuum of OIT Algorithms*, HPG 2016 | Author/NVIDIA-hosted PDF `https://research.nvidia.com/sites/default/files/pubs/2016-06_Exploring-and-Expanding/hpg16_oitContinuum.pdf` (§1-§3, §5 read) | Used as a peer-reviewed SECONDARY classification of MLAB/AT/HT; never as a substitute for the papers. |
| APPLE-OIT | Apple, sample "Implementing order-independent transparency with image blocks" | `https://developer.apple.com/documentation/metal/implementing-order-independent-transparency-with-image-blocks` (documentation text and inline code listings read through the page's JSON; the sample project archive was NOT downloaded) | Code facts below come from the listings embedded in the documentation page only. |
| APPLE-TBDR | Apple, article "Tailor your apps for Apple GPUs and tile-based deferred rendering" | `https://developer.apple.com/documentation/metal/tailor-your-apps-for-apple-gpus-and-tile-based-deferred-rendering` | Read. |
| APPLE-A11 | Apple Tech Talks "Metal 2 on A11": Imageblocks (603), Tile Shading (604), Raster Order Groups (605) | `https://developer.apple.com/videos/play/tech-talks/603/`, `.../604/`, `.../605/` (transcripts) | Transcript passages read; slides not inspected. |
| APPLE-FST | Apple, *Metal Feature Set Tables* (PDF, 18 pages, footer "October 23, 2026") | `https://developer.apple.com/metal/capabilities/` (the URL serves the PDF directly) | Read as text. Side effect: the fetch tool stored a copy of this 3 MB PDF in its own tool-results cache; it was not used. |
| ARM-TLS | Bjørge, Martin, Kakarlapudi, Fredriksen (ARM), *Efficient Rendering with Tile Local Storage*, SIGGRAPH 2014 talk, slides with speaker notes | `https://community.arm.com/cfs-file/__key/telligent-evolution-components-attachments/01-2066-00-00-00-00-55-34/siggraph14_2D00_Bjorge_2D00_TLS_2D00_presentation.pdf` | Speaker notes read; images not inspected. Author list as given in the notes ("joint work with Marius, Sam, and Sandeep", presenter Jan-Harald); full names from the extension contributor list and the file name: the exact author order is UNVERIFIED. |
| PLS | Khronos, `EXT_shader_pixel_local_storage`, revision 7 (2022-09-06) | `https://registry.khronos.org/OpenGL/extensions/EXT/EXT_shader_pixel_local_storage.txt` | Read. |
| HT | Maule, Comba, Torchelsen, Bastos, *Hybrid Transparency*, I3D 2013, pp. 103-118, DOI 10.1145/2448196.2448212 | NOT READ (no accessible copy found) | Everything said about HT below is second-hand from MLAB §4-§5, MBOIT §2 and WYMAN, and is marked as such. |

## 1. Multi-Layer Alpha Blending (MLAB), Salvi and Vaidyanathan, I3D 2014

Source for every item in this section unless noted: MLAB preprint (see section 0), cited as "MLAB §n".

### 1.1 Per-pixel data structure

- A "blending array B" with m rows per pixel; "each row j including accumulated pre-multiplied color A_j, transmittance T_j and distance from the viewer Z_j" (MLAB §3.1). So each layer stores **premultiplied colour (RGB), a scalar transmittance and a depth**. Fragment notation: f = (p, t, z) with p = "the fragment pre-multiplied alpha color c_i·α_i" and t = 1 − α (MLAB §2, Eq. 1-2, and §3).
- Initial state: every row is "black and fully transparent fragments located at infinite distance from the viewer": A_j = 0, T_j = 1, Z_j = ∞ (MLAB §3.1).
- Rows are kept sorted front to back (MLAB §3.1: "If the blending array rows are sorted in front-to-back order Equation 1 becomes" Eq. 5).

### 1.2 Insertion rule

- "To add a new fragment f_new = (p_new, t_new, z_new) we perform an ordered insertion of a new jth row vector such that: Z_{0...j−1} < z_new ≤ Z_{j...m−1}" (MLAB §3.1). The array temporarily has m+1 rows (B′).
- Listing 1 implements it as a one-pass bubble insertion over m+1 slots with the test `if (f.z <= B[i].z)` (swap), then the merge (MLAB §4, Listing 1). Note the `<=`: a new fragment with a depth equal to a stored row goes IN FRONT of it.
- The insertion never blends the new fragment into an existing row: the new fragment always becomes its own row first; blending happens only in the compression step (MLAB §3.1-3.2, Listing 1).

### 1.3 Merge (overflow) rule: exact formula

- When B′ has m+1 rows, two NEIGHBOURING rows i and i+1 are merged into row i (MLAB §3.2): "Removing one row would throw away important information, instead we opt for merging two neighboring rows i and i + 1 into a new ith row."
- Formula (MLAB §3.2, Eq. 7-8): `A_merge = A′_i + A′_{i+1} · T′_i`, `T_merge = T′_i · T′_{i+1}`, and "we assign Z_i, the depth of the closest row, to the newly merged row. This guarantees convergence with the image rendered by a z-buffer when a fragment's transmittance is equal to zero (i.e. fully opaque fragments)."
  This is the "under" operator applied to the two rows (front row over back row) [own derivation: reading of Eq. 7-8].
- WHICH pair: the paper tested six metrics by visual inspection (colour delta, transmittance, distance and their products) and chose the smallest transmittance: "Overall we found that merging the row pair with the smallest transmittance, produced the most visually pleasing images. Since the transmittance function is monotonically decreasing [Salvi et al. 2011], the row pair with the smallest transmittance always comprises the last two rows of the blending array B′. This makes our implementation both simpler and faster." (MLAB §3.3). So: **always the two FARTHEST rows** (`B[m-1]` and `B[m]` in Listing 1):
  `merge.a = B[m-1].a + B[m].a * B[m-1].t; merge.t = B[m-1].t * B[m].t; merge.z = B[m-1].z;` (MLAB §4, Listing 1).
- The merge itself is lossless for the pixel colour: "MLAB compression step does not introduce any error in the final pixel color; only future fragments can generate compositing errors and only if they fall in between previously merged rows." (MLAB §4.1). Also §3.3: "A new incoming fragment spatially located between previously merged rows will erroneously affect both rows, not just the one behind it."

### 1.4 Order dependence (the paper's own statements)

- Abstract/introduction: the approximation "is weakly dependent upon primitive submission order" (MLAB §1).
- "our data compression scheme is weakly order-dependent (i.e. it becomes order-independent only when the number of rows in the blending array is as large as the number of contributing fragments), therefore updates must also happen in a well-defined order to guarantee temporally stable results." (MLAB §4).
- "As noted in Section 4 our algorithm, unlike HT, is not fully order-independent. ... complex transparent objects overlapping in image space might sometimes reveal order-dependent artifacts. As illustrated in Figure 4 simply swapping the order of rendering of a hair mesh and a group of particles can generate visible artifacts. In these cases a substantial increase in the number of layers does not usually produce a significantly improved image." (MLAB §5.3; Figure 4 uses MLAB8).
- Coherent streams are exact with one row: "MLAB can correctly composite any number of fragments that happen to be sorted in front-to-back or back-to-front order using a blending array with just one entry" (MLAB §4.1).
- Explanation of the failure: merged rows that are "only partially occluded (i.e. not all particles will have been rendered yet)" produce visible artefacts; rendering the dense particle layer first and hair last hides the merged rows "behind a thick layer of particles" (MLAB §5.3).

### 1.5 How many layers are enough: what the paper measured

- **No numeric error metric is reported** (no RMSE/PSNR table). Quality is judged by "visual inspection of five complex scenes" with difference images "enhanced by a factor of four" against an A-buffer reference (MLAB §5.1 and Figure 3 caption).
- Selection procedure: "For MLAB the smallest size of the blending array was selected on a per scene basis by inspecting different configurations. We then chose a blending array size that resulted in images that were not perceivably different from the reference solution." (MLAB §5).
- Results per scene (MLAB §5.1, Figure 3 labels): HAIR "very similar to the reference HAIR image with just four layers (i.e. a 4-row blending array), while both HT and AT cannot produce the same image quality even with twice the number of layers"; PARTICLES "a very high quality image with only two layers"; FOREST all methods good, MLAB "converges to the correct solution using half the memory" of HT; PWRPLANT "MLAB can approach the reference solution with only 2 layers"; TEAPOTS shown with MLAB2. Figure 3 labels: HAIR = MLAB4 vs AT8/HT4/HT8, all other scenes = MLAB2 vs AT4/HT2/HT4.
- Fragment counts of those scenes: HAIR 10.6 M, PARTICLES 6.1 M, FOREST 6.0 M, PWRPLANT 2.3 M, TEAPOTS 6.0 M at 1280×720 (MLAB Table 1, §5).
- 8 layers appear only in the failure case (Figure 4, "Both images are generated with MLAB8"), where more layers did not help (MLAB §5.3).
- The task brief asked for "error measurements for 2/4/8 layers": the paper has none; it has the per-scene visual choices above. Any numeric error per layer count attributed to this paper would be a misattribution.
- **Error bound: none.** The only analytic statements are (a) exactness when m ≥ number of contributing fragments (MLAB §4), (b) exactness for sorted input with m = 1 (MLAB §4.1), (c) the merge preserves the colour of what has already been composited (MLAB §4.1), (d) the total transmittance used for the background is the plain product of all t_i, which merging preserves (Eq. 6 and Eq. 8; [own derivation] that this makes the opaque-background weight exact for any m and any order).

### 1.6 Memory per pixel

- "each array row encodes premultiplied alpha, color (3 bytes), transmittance (1 byte) and distance from the viewer (4 bytes), for a total of 8 bytes" (MLAB §4.2). I.e. RGB8 premultiplied colour + 8-bit transmittance + 32-bit depth = **8 bytes per layer**, "8 × m bytes for the blending array".
- Figure 1: "using only 16 (left and middle images) or 32 (right image) bytes per pixel" = 2 or 4 layers.
- Table 1: MLAB/HT 14.1 MB (28.2 MB) at 1280×720 for all scenes except HAIR 28.2 (56.4) MB, versus A-buffer/AT 29.8-124.8 MB ("12 bytes per fragment") (MLAB Table 1).
- The paper's colour is 8-bit LDR. HDR or wider formats are not discussed in the paper. A later comparison stored 16-bit colour channels and 16-bit depth and lists 160 bits (2 layers) and 320 bits (4 layers) per pixel for MLAB (MBOIT §7 and Table 1; see section 3.6).

### 1.7 Final resolve over the opaque background

- Transparent colour: `A_transp = Σ_{j=0}^{m−1} A_j · Π_{i=0}^{j−1} T_i` with T_{−1} = 1 (MLAB Eq. 5).
- Final pixel: `A_pixel = A_opaque · Π_{i=0}^{m−1} T_i + A_transp` (MLAB Eq. 6). "the last row transmittance T_{m−1} is not used to calculate A_transp but it is required to composite the transparent fragments over an opaque background".
- Single geometry pass: "adopting a single rendering pass method that directly evaluates Equation 1 without explicitly building a separate transmittance function" (MLAB §2 end); Figure 2 legend lists "Shade, Composite & Resolve" for it.

### 1.8 Ordered / atomic per-pixel access

- "concurrently shaded fragments that cover the same pixel will update the same memory locations, causing data races. Since it is not possible to map our algorithm to a sequence of atomic operations, the entire per-pixel data structure must be updated atomically. ... updates must also happen in a well-defined order to guarantee temporally stable results. Even software or hardware support for per-pixel spin-locks or critical sections wouldn't be enough to correctly implement our algorithm on the GPU, since 3D APIs do not dictate any particular order for fragment shading." (MLAB §4).
- The paper's mechanism: Intel "pixel synchronization", which "enables fragments that map to the same pixel to perform any type and number of read-modify-write operations in primitive submission order and without incurring data races"; cost "never exceeded more than 10% of the total rendering time"; "a similar feature is available through OpenGL extensions that enable reading the content of the frame buffer from the pixel shader ... (e.g. GL_EXT_shader_framebuffer_fetch)" (MLAB §4).
- The paper does NOT mention raster order groups (a Metal feature introduced later); mapping "pixel synchronization" to Metal raster order groups is an inference supported by Apple's documentation (section 5), not by this paper.
- Test hardware: Intel i7-4950HQ with Iris Pro 5200, 1280×720 (MLAB §5). Timings are only a bar chart (Figure 2); MLAB "scale[s] almost linearly with the number of layers" with simple shaders (MLAB §5.2).

### 1.9 MSAA

- Listed as future work: "extend our algorithm to support multi-sample anti-aliasing (MSAA) using a per-pixel data structure, instead of storing and updating a per-sample blending array" (MLAB §6). So the published algorithm with MSAA means one blending array per sample.

## 2. Adaptive Transparency (AT, "AOIT"), Salvi, Montgomery, Lefohn, HPG 2011

Source for every item unless noted: AT PDF (see section 0), cited as "AT §n". ("AOIT" is the name Intel used for its later sample; the paper calls the method "adaptive transparency (AT)".)

### 2.1 Per-pixel data structure

- A compressed **visibility (transmittance) function** only, no colour: "represent visibility as a sequence of depth and transmittance pairs (z_i, 1 − α_i) that we call nodes" (AT §3.1), a product of step functions H_{z,α} (Eq. 6).
- For efficiency each node stores the accumulated transmittance: "storing instead (z_i, Π_{m=0}^{i} (1 − α_m)) in each node rather than (z_i, 1 − α_i)" (AT §3.3). Nodes are kept sorted front to back by ordered insertion (AT §3.3).
- "the zeroth node (which represents the transmittance before the first fragment, i.e., 1) is implicit and consumes no memory nor can be removed" (AT §3.2).
- Budget: "a fixed memory budget of N nodes to each pixel" (AT §3.2). Bytes per node are not stated in the paper; the fixed-memory variant was not implemented on hardware of the time (AT §4.1, §6). A later implementation lists 128 bits for 4 nodes with 16-bit depth (MBOIT Table 1) = 32 bits per node [own derivation: 16-bit depth + 16-bit transmittance is the consistent split, the split itself is not stated].

### 2.2 Insertion and compression

- Insertion multiplies the tail: "This operation can be efficiently carried out every time we insert a new fragment by simply multiplying the current visibility curve with the step function representing the new fragment." (AT §3.3).
- Compression: "When a node is inserted that does not fit in budget, we remove the node that generates the smallest error to the integration over the visibility function which, due to the step-nature of our basis function, is a simple comparison of rectangle areas. ... we remove node j given by Equation 7": `argmin_j { (vis(z_{j−1}) − vis(z_j)) · (z_j − z_{j−1}) }` (AT §3.2, Eq. 7).
- Under- vs over-estimation: removing a node as-is overestimates transmittance; "Alternatively, when the node is removed the previous node's transmittance can also be modified such that the compressed representation is an underestimate." "We've found that the best image quality is obtained by always removing the node using the underestimating technique. Another important side-effect of this, is that the represented visibility at infinity (the total transmittance of all fragments) is always correct, even if the furthest node is removed." (AT §3.2).
- Bias: the metric "is naturally biased towards preserving details that are closer to the viewer" (AT §3.4).

### 2.3 Pass structure and resolve

- Two passes over transparent geometry in the intended fixed-memory form: "1. Render opaque geometry into color buffer A 2. Render transparent geometry to build per-pixel visibility function, vis(z) 3. Render transparent geometry, determine visibility by sampling vis(z) and composite into color buffer B 4. Generate final image by combining color buffers A and B" (AT §4). Colour of a fragment: `c_i·α_i·vis(z_i)` summed (AT Eq. 1-2).
- Background: uses the exact total transmittance, "the compression used by adaptive transparency never modifies this value, maintaining the exact total transmittance, so no extra passes are required nor corrections to the compositing equation" (AT §4).
- What was actually implemented and measured (DX11 prototype): per-pixel linked lists of ALL fragments (unbounded memory), then one full-screen pass that builds vis(z) and composites: "This prototype does not operate in bounded memory" (AT §4.1). Table 1: AT memory 72.6-174.6 MB at 1280×720, the same as the A-buffer reference.

### 2.4 Order dependence, atomicity

- "It is not possible to implement the adaptive transparency algorithm as described above on current DirectX11-class GPUs because multiple fragments that map to the same pixel can be concurrently shaded causing data races. In fact pixel shaders do not support critical sections nor can AT be implemented with the existing fixed-function framebuffer operations" (AT §4.1). It needs "read-modify-write operations on the framebuffer protected by critical sections" (AT §4).
- The paper calls the method order-independent ("all independent of the ordering of the transparent fragments", AT §6) but measures only "negligible sensitivity to primitives ordering when using more than ~8 nodes per pixel" (AT §5.1). The lossy compression depends on arrival order [own derivation from §3.2: which node is removed depends on the nodes present at that moment]; later papers classify AT as order-dependent: "All these heuristics are not order-independent and necessitate a deterministic pipeline order" (MBOIT §2, about k-buffer, AVSM, AT and MLAB).

### 2.5 Node counts and error

- Figure 1 / Figure 6: 24 nodes (SMOKE, max depth complexity 312), 16 nodes (HAIR, 663), 8 nodes (FOREST, 45) (AT Figure 1 caption, Table 1).
- No numeric error table; difference images "enhanced by a factor of eight" (AT §5.1) and visibility-curve plots (Figure 8). No error bound.
- Known bias reported by later papers: AT "tends to underestimate the transmittance function" and "produces noticeable darkening artifacts especially in the PARTICLES scene" (MLAB §5.1.1); "Adaptive transparency ... additionally underestimates the transmittance in the center region where many teapots overlap" (MBOIT §7.1).

### 2.6 How MLAB differs from AT (from the MLAB paper)

- MLAB is single pass and stores COLOUR in the layers; AT stores only the transmittance function and needs a second geometry pass (or a fragment list) to composite: MLAB "directly evaluates Equation 1 without explicitly building a separate transmittance function" (MLAB §2); merge metrics can use "pre-multiplied alpha color, which is typically not available to 2-pass methods like adaptive, stochastic or hybrid transparency" (MLAB §3.3).
- Compression: AT removes the node with the smallest area change anywhere in the curve (AT Eq. 7); MLAB always merges the two farthest rows (MLAB §3.3).
- Error character: AT compression biases the stored function (underestimate) for all later lookups (AT §3.2); MLAB's merge is exact for what is already there and errs only for later fragments that fall between merged rows (MLAB §4.1).
- Layer counts at similar quality in the MLAB paper: MLAB4 vs AT8 (HAIR), MLAB2 vs AT4 (others) (MLAB Figure 3); memory 8 bytes per MLAB row vs 12 bytes per captured fragment for the AT prototype (MLAB §4.2, Table 1).
- Both need ordered atomic per-pixel updates for a bounded-memory implementation (AT §4.1; MLAB §4).

## 3. Moment-Based OIT (MBOIT), Münstermann, Krumpen, Klein, Peters, 2018

Source for every item unless noted: MBOIT author's version (see section 0), cited as "MBOIT §n / p. 7:n".

### 3.1 What is stored per pixel

- The **absorbance** (negative log transmittance) as moments of depth: `A(z_f) = −ln T(z_f) = Σ_{z_l<z_f} −ln(1−α_l)`; the stored vector is `b = Σ_l −ln(1−α_l) · b(z_l)` with `b(z) = (1, z, z², ..., z^m)` for power moments, written with additive blending "into render targets with a total of m + 1 channels" (MBOIT §3.1).
- The zeroth moment b_0 = total absorbance MUST be stored (unlike moment shadow maps): "exp(−b_0) is the total transmittance which has to be applied as factor to the radiance of opaque surfaces during final compositing. Since it may take any non-negative value, we need to store it explicitly." (MBOIT §3.1).
- Variants and sizes (MBOIT Table 1, Figure 8 labels, §4.1): 4 power moments = 80 bits (16-bit) or 160 bits (32-bit float); 6 power moments = 112 or 224 bits; 3 trigonometric moments = 112 or 224 bits; 4 trigonometric moments = 144 or 288 bits. [own derivation of the split, consistent with §4.1 and §5.3: 16-bit variants = m × 16-bit fixed point + one half-float b_0; 32-bit variants = (m+1) × float32; a trigonometric moment is complex so "m trigonometric moments take as much space as 2·m power moments" (§5.3).] The paper also develops 8 power moments (§4.2) with results in the supplementary document (not read: UNVERIFIED details).
- Formats: single-precision float per moment is the straightforward version; the 16-bit version stores normalised moments b_1/b_0 ... b_m/b_0 with the quantisation transforms of Peters et al. 2017 and b_0 separately, "Due to the greater dynamic range of b_0, a half-precision float works best" (MBOIT §4.1).
- In addition, the colour accumulation target (RGB sum plus the normalisation sum in alpha) is needed; Table 1 memory figures are "not counting color buffers for accumulation" (MBOIT Table 1 caption, §3.4).

### 3.2 Pass structure

- "Transparent geometry is rendered twice, once to determine the transmittance function per pixel and once to composite all transparent surfaces." (MBOIT §3.1). "unlike multi-layer alpha blending and weighted blended OIT, our techniques require two transparent passes. In our implementation, the entire geometry pipeline runs twice. This overhead could be reduced by reusing transformed vertex data." (MBOIT §7.3).
- Pass 1: additive blending of the moment vector (no shading needed, only α and depth) (§3.1). Pass 2: shade, reconstruct T(z_f, b, β) and add `L_l · α_l · T` to an off-screen target (§3.2). Then a third full-screen compositing pass (0.06 ms, Table 1 caption).
- Compositing with renormalisation (MBOIT Eq. 2): `exp(−b_0)·L_n + (1 − exp(−b_0)) / (Σ α_l·T(z_l)) · Σ L_l·α_l·T(z_l)`; "The normalization value in the denominator is simply written to the alpha channel during the second additive rendering pass." Without it the result "is not energy conserving".
- Depth: bounding-sphere range [z_min, z_max] of all transparent geometry mapped to [−1, 1] with a logarithmic warp `z = (ln z_v − ln z_min)/(ln z_max − ln z_min)·2 − 1` (MBOIT §3.3).
- Reconstruction: Algorithm 1 (power moments: Cholesky solve, polynomial roots, Vandermonde solve) with an overestimation weight β, "We found that the overall result is more compelling when interpolating towards the upper bound using a weight around β = 0.25" (MBOIT §3.2, §4.1). Pixels with b_0 = 0 early-out (§3.2).

### 3.3 Numerical issues

- "numerical errors degrade the quality of moment-based reconstructions in practice when the depth range is unreasonably large" (§3.3).
- Biasing is required: "The biasing, which compensates for rounding errors, is also applied to this normalized vector"; values are in the supplementary (§4.1). "In practice, the biasing that is needed to compensate rounding errors degrades the reconstruction quality. For power moments, this problem is much greater than for trigonometric moments." (Figure 3 caption).
- 16-bit additive accumulation: "rounding errors accumulate as the number of fragments increases. The usual biasing strategies are still an effective countermeasure but the required strength of the bias is no longer scene independent. ... Even for the complicated scene in Figure 1, the usual bias values did not need to be increased by more than one order of magnitude." (§4.1).
- **The 16-bit variant is not plain additive blending**: "An implementation of the additive blending then requires that the stored vector is multiplied by b_0 before addition and divided by the updated b_0 before storage. This read-modify-write operation still does not require a deterministic pipeline order but on current hardware corresponding features offer the most practical implementation." (§4.1). In §7 they use rasterizer ordered views "Whenever needed for a deterministic pipeline order". So the 16-bit variants need per-pixel atomic read-modify-write (not ordering); the float32 variants need only additive blending.
- 8 power moments: "Even with single precision floats, these errors necessitate a biasing that diminishes the benefit of the greater number of power moments" (§4.2).
- α = 1 is outside the model: "Note that 0 ≤ α_l < 1 and thus 0 ≤ −ln(1 − α_l) < ∞" (§3.1). Fully opaque fragments have infinite absorbance [own derivation: they must be clamped or drawn as opaque].

### 3.4 Failure modes stated by the authors

- Intersections are blurred: "Intersections of transparent surfaces are more challenging and may be blurred out, dependent on the choice of moments and the number of present surfaces." (§1). "All techniques storing moments in 16 bits fail to produce a sharp line where the spheres intersect. ... Weighted blended OIT shares this artifact but multi-layer alpha blending with two layers or adaptive transparency with four nodes obtain a perfect result." (§7.1, Figure 8).
- Four power moments: "some surfaces appear to be occluded by nearby surfaces in the background" (§7.1). Six: "Only in places where surfaces with substantially different colors are close, there is some leaking." (§7.1).
- Alpha-mapped foliage: "Through the overestimation of β = 0.25, the transparent parts of the foliage end up being too dark. ... renormalization ... removes this artifact. However, it may end up propagating part of the error to another transparent surface. ... Overall, our technique is not ideal for rapidly changing alpha maps." (§7.1, Figure 7).
- Large depth range: "might pose a problem for scenes with extremely large depth range. The logarithmically warped depth is an effective countermeasure" (§8).
- No error bound on the final colour; the reconstruction gives sharp lower/upper bounds on the absorbance CDF for power moments (§3.2, §4.1) but the β interpolation and the trigonometric variant do "not get proper bounds" (§5.1).

### 3.5 Cost (their measurements)

- Hardware: NVIDIA GeForce GTX 1080 Ti, Intel Core i7-8700K, Direct3D 11.3 forward renderer (§7, §7.3). Scenes at 1920×1080: teapots 9.4 M transparent fragments, ship 18.7 M (Figure 10).
- Table 1, p. 7:17 (ms, "Diff." = full frame time minus the frame time of unsorted alpha blending; values are **teapots / ship**; memory is "additional memory in bits per pixel, not counting color buffers for accumulation"). Read twice from the PDF text layer, the second time with the column layout preserved:
  - MBOIT 4 power moments: 80 bits 1.2 / 2.3; 160 bits 1.5 / 2.7.
  - MBOIT 6 power moments: 112 bits 1.6 / 3.1; 224 bits 2.1 / 3.8.
  - MBOIT 3 trigonometric: 112 bits 2.2 / 4.2; 224 bits 2.6 / 4.9.
  - MBOIT 4 trigonometric: 144 bits 3.0 / 5.7; 288 bits 3.6 / 6.8.
  - Adaptive transparency 4 nodes, 128 bits: 1.8 / 3.3.
  - MLAB 2 layers, 160 bits: 1.4 / 2.6; 4 layers, 320 bits: 2.8 / 5.3.
  - Weighted blended, 8 bits: 0.10 / 0.16.
  - Per-pass split for the cheapest and the recommended MBOIT variants (teapots): 4 power moments 80 bits pass 1 = 0.94, pass 2 = 1.0; 6 power moments 112 bits pass 1 = 1.2, pass 2 = 1.1. MLAB 4 layers: pass 1 = 3.4, pass 2 (resolve) = 0.22. Unsorted alpha blending: 0.79 (teapots), 1.4 (ship).
  - The row label of the first group reads "Teapots" and of the second "Ship" in the layout-preserved text; the ship view has twice the fragments (Figure 10), consistent with the larger numbers.
- "The timings for the second pass of our techniques appear to be limited by compute since they are independent of the used quantization. ... timings for the first pass depend strongly on the quantization, which suggests that it is bandwidth limited." (§7.3).
- Figure 1 (1024², 49 million transparent fragments, full frame): MLAB 4 layers 16 ms; MBOIT 6 power moments 112 bits 12 ms; MBOIT 3 trigonometric 224 bits 16 ms; depth peeling 123 ms.

### 3.6 What MBOIT says about MLAB and AT (relevant to F16)

- "Layer-based approaches accumulate the transparent geometry into a fixed number of layers [Maule et al. 2013; Salvi et al. 2011; Salvi and Vaidyanathan 2014]. This accumulation still depends on the order in which it is performed and thus implementations require hardware that guarantees a deterministic pipeline order." (§1).
- Particles + mesh: "While multi-layer alpha blending [Salvi and Vaidyanathan 2014] works relatively well for the ship, it fails to accomplish proper occlusion through the particles and produces discontinuities along particle boundaries. It can be made to work well with six layers by sorting all particles and rendering them after the ship." (§7.1, Figure 1 uses MLAB with 4 layers).
- Their MLAB/AT implementation details: colours "render targets with 16 bits per channel", "Depth values for these techniques are stored in 16-bit fixed-point numbers using the warped depth from Section 3.3", data indexed "within 16 × 16 tiles through Morton codes to improve cache locality" (§7, §7.3).
- "Hybrid transparency [Maule et al. 2013] ... explicitly uses the layers for the k foremost surfaces. Thus, it is truly order-independent but fails in presence of many surfaces." (§2).

(Sections 4-9 follow.)
