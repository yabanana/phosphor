# F16 research: order-independent transparency algorithms (primary sources)

Status: complete for the questions asked (2026-11-18); limits and unread sources are listed in section 11.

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

## 4. Weighted Blended OIT (WBOIT), McGuire and Bavoil, JCGT 2013

Source for every item: WBOIT PDF (section 0), cited as "WBOIT §n / p. n".

### 4.1 Formula

- Unweighted new operator (Eq. 5, p. 127): `C_f = (Σ C_i / Σ α_i) · (1 − Π(1 − α_i)) + C_0 · Π(1 − α_i)` with C_i premultiplied colour and C_0 the background.
- Depth-weighted operator (Eq. 6, p. 128): `C_f = (Σ C_i·w(z_i, α_i) / Σ α_i·w(z_i, α_i)) · (1 − Π(1 − α_i)) + C_0 · Π(1 − α_i)`.
- "Independent of the weight function, the net coverage of the background remains exactly correct and the color will always be an interpolation of colors from the transparent surfaces–it never extrapolates beyond them" (§3.4, p. 128).
- Implementation (Listing 3, p. 131): accum target cleared to 0, blended `GL_ONE, GL_ONE`, receives `vec4(Ci, ai) * w(zi, ai)`; "revealage" target cleared to 1, blended `GL_ZERO, GL_ONE_MINUS_SRC_ALPHA`, receives `ai`; composite pass outputs `vec4(accum.rgb / clamp(accum.a, 1e-4, 5e4), r)` with blend `GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA`.

### 4.2 Weight functions (Eq. 7-10, p. 129; "tuned ... for 16-bit floating point accumulation buffers with 0.1 ≤ |z| ≤ 500")

Reconstructed from the PDF text layer (the fraction layout is linearised there; the forms below match the surviving constants and should be compared with the rendered page before being copied into code):

- Eq. 7: `w = α · max(10⁻², min(3×10³, 10 / (10⁻⁵ + (|z|/5)² + (|z|/200)⁶)))`
- Eq. 8: `w = α · max(10⁻², min(3×10³, 10 / (10⁻⁵ + (|z|/10)³ + (|z|/200)⁶)))`
- Eq. 9: `w = α · max(10⁻², min(3×10³, 0.03 / (10⁻⁵ + (|z|/200)⁴)))`
- Eq. 10: `w = α · max(10⁻², 3×10³ · (1 − d(z))³)` with d(z) = `gl_FragCoord.z` (Eq. 11).
- Scene-specific weights used in the figures: `[|z| + 5]⁻²` (Fig. 1), `z⁻⁴` (Fig. 4-5), `α²·z⁻⁶` (Fig. 6), `|z|⁻⁵` (Fig. 12), `10/(1 + 10·|z·k|⁵)` (Fig. 10-11) (§4).
- General recipe: "Any monotonically decreasing, non-zero function of |z| on the expected depth range" (§3.4); weights should also fall with coverage (p. 129).

### 4.3 Memory and passes

- "Low memory requirements: uses bounded, small additional space (3 to 5 additional scalars in one or two textures)" (§2, p. 125). The accumulation buffer is a 16-bit float RGBA target (weights tuned for it, p. 129) plus a one-channel revealage target (Listing 3). The revealage channel format is not named in the paper [own derivation: RGBA16F + R8 = 9 bytes per pixel; MBOIT Table 1 lists "8" bits of additional memory for WBOIT "not counting color buffers for accumulation"].
- One pass over transparent geometry plus a full-screen composite: coverage of the background is "obtained in a single pass over the geometry and without requiring multisampling" (§3.3, p. 128); "only requires render-to-texture and conventional blending" (§2).
- Monochrome variant packs everything in one target (p. 130).

### 4.4 Failure modes stated by the authors

- "The quality of the approximation for the new method with depth weights is worst in scenes with large depth ranges that contain tight clusters of differently-colored transparent surfaces submitted in a single rendering pass. In this case, it is hard to choose a depth weight function that will discriminate within a cluster as well as between clusters." (§3.4.1, p. 132).
- "depth-weighted results are surface order-independent but not translation-invariant along the depth axis. For example, moving the entire scene to a different depth range can change its color." (§3.4.1).
- Precision: "Without the range clamping in these functions, underflow will result in overly-dark areas where α is small and |z| is large. Overflow will result in infinity ... The maximum finite 16-bit floating point number is 6.55 × 10⁴, so even with the clamping, these will saturate after about 20 layers close to the camera" (p. 129).
- Silhouette leak without weights: opaque objects behind fog become visible because "the blended color is brighter within their silhouettes than outside" (§4, Fig. 7); in a game it reveals a concealed character (Fig. 8).
- Weights are scene tuned: "For individual result figures in this paper we give weight functions that we tuned for those scenes." (p. 129); improperly tuned weights "produce the silhouette artifacts" (Fig. 11).
- Implicit assumptions (§3.4.1): uncorrelated coverage between layers; "Surfaces either have similar colors or are distributed relatively uniformly in depth"; colour precision matters most for nearby surfaces.
- Later papers' judgement: "results are inaccurate" / "the results differ from the ground truth substantially and occlusion cues are lost" (MBOIT §1-§2); "WBOIT fails badly, revealing too much of the sphere" inside a particle system (WAVELET §4.2).
- No error bound; the method is a heuristic ("a stateless heuristic approximating the true visibility function", §3.4).

## 5. MLAB / A-buffer variants on tile-based GPUs with tile memory

### 5.1 Apple (imageblocks, tile shaders, raster order groups)

- Apple names MLAB explicitly as an imageblock use: "reconfigure the imageblock to implement an approximate order-independent transparency technique called Multi-Layer Alpha Blending" (Tech Talk 604, Tile Shading, transcript, `https://developer.apple.com/videos/play/tech-talks/604/`).
- Raster order group semantics: "Accesses through those pointers are then done in a per-pixel submission order. The hardware will wait for any older Fragment Shader Threads that overlap with the current thread to finish before the current thread is allowed to proceed. ... It provides ordered mutual exclusion" (Tech Talk 605, transcript, `https://developer.apple.com/videos/play/tech-talks/605/`). This is exactly the "ordered atomic update" MLAB §4 requires [own derivation of the match].
- "Raster Order Groups can now apply to tile memory too" and multiple groups remove over-synchronisation (Tech Talk 605). "Raster order groups offer ordered memory operations from fragment shaders and simplify rendering techniques, such as order-independent transparency, dual-layer geometry buffers, and voxelization." (APPLE-TBDR, section "Sequence operations with raster order groups").
- Transition rule: "If you want to rearrange your imageblock contents or change which fields a Raster Order Group protects, you need to put a tile shader in the middle"; tile shaders "do not launch until all fragment shader threads prior have completed" and "also have a full barrier after they execute" (Tech Talk 605).
- Apple's described OIT pattern in that talk: "declare our imageblock to store an array of color and depth pairs. Each forward-shading fragment adds an entry to this array with some handling of overflow. And at the end of my tile, I'll sort and blend back to front" (Tech Talk 605).
- **Apple's OIT sample is NOT MLAB.** It is a k-nearest-layers buffer that DROPS the overflow (APPLE-OIT):
  - Layout: `rgba8unorm<half4> colors [[raster_order_group(0)]] [kNumLayers]; half depths [[raster_order_group(0)]] [kNumLayers];` in an explicit imageblock, `static constexpr constant short kNumLayers = 4;` (APPLE-OIT listings). [own derivation: 4 × (4 + 2) = 24 bytes of explicit imageblock per pixel.]
  - Overflow: "If the number of transparent layers for any pixel exceeds kNumLayers, the processTransparentFragment shader drops the excess values. The subsequent blending shader ignores those color values that yield a technically incorrect result." and "It also discards fragment values with the farthest depth value when fragment values occupy all layers." (APPLE-OIT, "Set up storage" and "Layer transparent geometry").
  - Insertion: `bool insert = (depth <= layerDepth);` swap loop over kNumLayers (same `<=` tie rule as MLAB Listing 1).
  - Resolve: full-screen quad, back to front over the layers: `out.xyz = layerColor.xyz + (1.0h - layerColor.w) * out.xyz;` starting from the opaque colour read from the colour attachment in the same raster order group (APPLE-OIT listings). Colour is RGBA8 LDR; whether `finalColor` is premultiplied is not shown in the documentation listings (UNVERIFIED; the blend formula implies premultiplied RGB with alpha in w).
  - Init: a tile kernel (`dispatchThreadsPerTile`) writes zeros to colours and `INFINITY` to depths (APPLE-OIT).
  - Tile memory trade-off: "the GPU uses tile memory for both rasterization data and image block data. You need to balance the dimensions chosen for the tile size with that of the value for kNumLayers. If these values exceed the amount of tile memory ... creation of the render pass fails." (APPLE-OIT, "Reserve tile memory").
  - Requirements: "image block and tile shader features, which are a part of the [Apple4] feature set" (APPLE-OIT).
- Limits (APPLE-FST, limits tables): "Maximum explicit image block allocation" 32 KB (Apple4 to Apple11); "Maximum implicit image block allocation" 128 KB (Apple4-Apple8), 256 KB (Apple9-Apple11); "Maximum explicit image block size, per pixel, per sample, when using multiple color render targets" 64 B (Apple4-Apple11); implicit 64 B (Apple4-Apple6) / 128 B (Apple7+); "Maximum number of raster order groups, per fragment function" 8; maximum tile size 32×32 (no MSAA and 2x), 32×16 (4x), 16×16 (8x, Apple10+); footnote 6: "You can allocate memory between imageblock and threadgroup memory, but the sum of these allocations can't exceed the maximum total image block memory limit." Feature availability: Imageblocks, Tile shaders, Raster order groups from Apple4; Programmable blending from Apple2 (APPLE-FST, feature table).
  - [own derivation] 32 KB / (32×32 pixels) = 32 B per pixel and the 64 B per-sample cap are consistent with the repository's own B-15 measurement (24 B explicit at 32×32 and 56 B at 32×16 / 16×16, "reported = explicit + 8", `docs/APPLE_SOC_PLAYBOOK.md` S-TBDR-1). The 8-byte difference is the repository's measurement, not an Apple statement.
- Not found in Apple material: any Apple-published MLAB implementation with layer counts, any HDR or RGB-transmittance layer format. UNVERIFIED that the downloadable sample project matches the documentation listings (the archive was not downloaded).

### 5.2 ARM (pixel local storage, Mali)

- ARM implemented MLAB on tile memory through `EXT_shader_pixel_local_storage`: "Multi-layer alpha blending ... operates in a single rendering pass and in bounded memory. In other words a perfect fit for PLS." (ARM-TLS, slide 19 notes).
- Layer counts and formats: "We implemented two versions of Multi-Layer Alpha Blending for PLS, one with 2 layers and one with 3 layers. ... (The original paper used 4 layers, but we're limited by the amount of pixel local storage on current implementations.) The one with 2 layers is partitioned with RGBA8 for color and 32-bit float for depth. The 3 layer version stores the 3 colors as RGBA8, while the depth values are stored as 10-bit unsigned normalized values. This yields quite low precision for depth, but may be OK for some scenes." (ARM-TLS, slide 20 notes).
- Budget: "The amount of per-pixel TLS available on the GPU we tested with is 128-bits/pixel ... which at a tile size of 16x16 is 4k of TLS in total." (ARM-TLS, slide 41 notes). Device: "Note 10.1 device running a Mali-T628MP6 GPU" (slide 32 notes).
- Alternative "Adaptive Range" blending (3 RGBA8 colours + 2 FP16 for the depth range): "quality-wise it's somewhere between MLAB2 and MLAB3" and the fastest; "since it only keeps track of the depth range it doesn't scale as well as MLAB – especially when the fragments are far apart and highly out of order" (slides 21-23, 32 notes).
- Quality notes: MLAB2 "obvious artifact on the lower left sphere"; MLAB3 "gets us closer, but some depth artifacts on the middle sphere" (slides 27, 29 notes; reference = depth peeling with 20 layers, slide 24).
- Ordering guarantee of PLS: "all operations on the PLS happen in fragment submission order. The pipeline enforces this" (slide 11 notes). Spec: "Pixel local storage variable reads and writes within a single shader invocation are processed in order." (PLS, GLSL section). Formats are 32-bit words (r11f_g11f_b10f, r32f, rg16f, rgb10_a2, rgba8, rg16 and integer variants) and the minimum `MAX_SHADER_PIXEL_LOCAL_STORAGE_FAST_SIZE_EXT` is 16 bytes (PLS, "New Implementation Dependent State"; revision history "Increased minimum maximum storage to 16 bytes").
- No MSAA: "PLS does not support MSAA and can only be enabled on non-MSAA framebuffers" (ARM-TLS, slide 42 notes).
- A later ARM blog post repeats a 2-layer MLAB with RGBA8 colour and R32F depth (`https://developer.arm.com/community/arm-community-blogs/b/mobile-graphics-and-gaming-blog/posts/advanced-shading-techniques-with-pixel-local-storage`, read only through an automated summary: UNVERIFIED in detail).

### 5.3 Imagination, Qualcomm

- Imagination contributed to the PLS extension (contributor "Tobias Hector, Imagination Technologies", PLS header; "cross-vendor support with backing and contributions from Imagination Technologies", ARM-TLS slide 2 notes). Imagination's extension reference describes PLS for "a bandwidth-free linked-list approach for generating order independent blending" without naming an algorithm, a byte count or a layer count (`https://docs.imgtec.com/reference-manuals/open-gl-es-extensions/html/topics/GL_EXT/shader-pixel-local-storage.html`, read only through an automated summary: UNVERIFIED in detail).
- Qualcomm: no primary Adreno document on MLAB or tile-memory OIT was found in this session. NOT FOUND (not evidence of absence).

## 6. Coloured (RGB) transmittance per layer: what the papers say

- **MLAB**: each row stores one scalar transmittance, "transmittance (1 byte)" (MLAB §4.2); fragments are (p, t, z) with scalar t = 1 − α (MLAB §2-§3). The paper does not discuss RGB transmittance. [own derivation] Eq. 5-8 are linear per colour channel, so replacing the scalar T by an RGB triple keeps the insertion, merge and resolve formulas channel-wise valid; the cost is two more channels per layer, and the paper's "merge the smallest transmittance" argument still selects the last two rows because each channel is monotonically decreasing. None of this is stated or tested in the paper.
- **AT**: nodes are (depth, scalar transmittance) (AT §3.1, §3.3). No RGB discussion.
- **MBOIT**: scalar opacity α_l and scalar absorbance only (MBOIT §2-§3); coloured transmission appears only as a property of another method: "Phenomenological transparency adds colored transmission and various other effects" (MBOIT §2). [own derivation] RGB absorbance would need three moment vectors.
- **WBOIT**: "Partial coverage alone cannot accurately model colored or refractive glass, although it is often used in practice to approximate glass." (WBOIT §1, p. 123). "We've assumed partial coverage transparency throughout, where the background intensity is attenuated during compositing but its hue is unaltered. When bandwidth is not the bottleneck, non-refractive colored transmission can be implemented as a simple extension by processing a separate coverage value per color channel. This is similar to the way that colored stochastic shadow maps are implemented [McGuire and Enderton 2011]." (WBOIT p. 130).
- **Phenomenological (I3D 2016)**: adds a transmission buffer β_rgb next to the accumulation A_rgba (PHENOM §3). "Transmissive modulation of the opaque background as captured in β is exact. However, transmissive surfaces don't modulate each other in the A channels, so sometimes they have an ambiguous appearance where they overlap in the image. For example, a white glossy highlight on a distant glass surface will not be colored in A by a foreground glass object with highly saturated transmission color" (PHENOM §5, "Modulate and Combine"); the fix is a heuristic that blends "50% of the hue of β into A" (Eq. 13). Footnote 1: "This can be done in one pass for monochrome transmission or on hardware with programmable blending. Fixed-function blending cannot simultaneously modulate and accumulate with λ-varying constants." Cost: "Our full algorithm requires only 112 bits/pixel of framebuffer write bandwidth and storage during the key Transparency stage 2. For α-only scenes, this drops to 88 bits/pixel. In comparison, Salvi and Viadyanathan's method [2014] with a (k = 4)-buffer for α requires 256 bits/pixel" (PHENOM §7). Thickness caveat: transmission assumes "light travels a fixed distance through a medium after the surface before exiting; otherwise one would have to apply Beer's law ... It is a poor approximation for something like an ice sculpture" (PHENOM §4.1).
- **Wavelet transparency (preprint)**: coefficients are stored per colour channel: "For wavelets of rank N we store 2^(N+1) coefficients per channel, packed into 32 bits with a shared exponent in the form E5B9G9R9. ... rank N = 3 wavelets encode 48 coefficients in 64 bytes per pixel total." (WAVELET §2.3.1). General remark: the OIT families "all can be extended to perform not just partial coverage but also correct modulation of color during transmission by processing color channels coverage independently; efficient solutions have been demonstrated for stochastic [ME11] and WBOIT [MB13]." (WAVELET §1.3).
- Summary [own derivation]: no layered (k-buffer) paper read here stores or evaluates RGB transmittance per layer; the published colour-transmission solutions are in the blended (WBOIT/phenomenological) and function-fitting (wavelet) families. An MLAB with RGB transmittance per layer is a straightforward but unpublished extension and must be validated by this project's own sorted reference.

## 7. Determinism: which techniques give the same image for any submission order

"Order-independent algorithms consume arbitrarily-ordered primitives yet give identical results for all orderings." (WYMAN §1). "Algorithms that merge fragments reintroduce weak order dependence if their merge uses order-dependent operators. Some researchers define weak order dependence to mean that algorithms provide stable results if geometry order remains consistent between frames." (WYMAN §2.1).

| Technique | Same image for any submission order? | Condition / source |
|---|---|---|
| A-buffer (store all, sort) | Yes (reference) | Unbounded memory (AT §2; MLAB §1). |
| MLAB | Only while the per-pixel fragment count ≤ m | "it becomes order-independent only when the number of rows in the blending array is as large as the number of contributing fragments" (MLAB §4). Above m: "weakly order-dependent"; needs a fixed submission order for temporal stability (MLAB §4); swapping two objects can change the image visibly (MLAB §5.3, Fig. 4). Also exact for input already sorted front-to-back or back-to-front (MLAB §4.1). |
| AT | Only while fragment count ≤ N [own derivation]; measured "negligible sensitivity to primitives ordering when using more than ~8 nodes per pixel" (AT §5.1) | Classified "not order-independent" with MLAB and k-buffers by MBOIT §2. Fixed-memory form needs critical sections (AT §4). |
| k nearest layers with dropped overflow (Apple sample) | Yes for the kept set, for any count [own derivation: the k nearest fragments do not depend on arrival order] | But the dropped fragments, and their attenuation of the background, are lost: "technically incorrect result" (APPLE-OIT). |
| Hybrid transparency (k nearest + averaged tail) | Yes: "HT is fully order-independent" (MLAB §4); "truly order-independent but fails in presence of many surfaces" (MBOIT §2) | Second-hand: the HT paper was not read. |
| WBOIT / phenomenological | Yes: commutative sums and products ("Redefine the compositing operator so that its arguments commute", WBOIT §2) | "surface order-independent but not translation-invariant along the depth axis" (WBOIT §3.4.1). |
| MBOIT | Yes: "The resulting techniques are completely order-independent" (abstract); "Even when no consistent pipeline order is maintained, the results remain unchanged." (MBOIT §1) | 16-bit variants need an atomic read-modify-write but "still does not require a deterministic pipeline order" (MBOIT §4.1). |
| Wavelet | Yes ("unordered passes", WAVELET §2.1) | "lacks shift invariance ... the visibility approximation of a fixed scene can change under camera motion along the view vector" (WAVELET §5). |
| Stochastic transparency | Yes in expectation, with noise | "Todays only consistent and unbiased algorithms with strict order independence are simple variants of stochastic transparency" (WYMAN §2.1). |

Caveats that are [own derivation], not in the papers:

- "Same image" for the additive methods (WBOIT, MBOIT, wavelet) is exact only up to floating-point rounding: floating-point addition is not associative, so a different submission order can change the last bits of the accumulated sums. A bit-exact equality test across orders is not guaranteed by these papers; an epsilon comparison is the defensible test.
- For MLAB and the Apple-style k-buffer, fragments with EQUAL depth are ordered by arrival (`f.z <= B[i].z`, MLAB Listing 1; `depth <= layerDepth`, APPLE-OIT), so coincident surfaces are order-dependent even below the layer limit.
- MLAB below the limit is order-independent in exact arithmetic; with quantised layer storage (8-bit colour, MLAB §4.2) the stored rows are identical for any order (no arithmetic happens before the resolve when no merge occurs), so the result is also bit-identical in that regime.

## 8. Dense particle overlap (many layers per pixel): what the literature recommends

- **MLAB alone degrades and depends on order.** MLAB's own failure case is hair + particles with 8 layers, where "a substantial increase in the number of layers does not usually produce a significantly improved image" (MLAB §5.3). Its own PARTICLES scene (6.1 M fragments) was judged "very high quality" with 2 layers (MLAB §5.1.1), i.e. the result depends on the coherence of the stream: "MLAB naturally exploits the spatial coherence of the stream of incoming fragments, while its image quality tends to deteriorate when such coherence is lost" (MLAB §4.1).
- **Sort the particles and draw them after the meshes.** "While multi-layer alpha blending ... works relatively well for the ship, it fails to accomplish proper occlusion through the particles and produces discontinuities along particle boundaries. It can be made to work well with six layers by sorting all particles and rendering them after the ship." (MBOIT §7.1). The MLAB paper's explanation supports the same order: render the dense layer so that later merges happen "behind a thick layer of particles" (MLAB §5.3). [own derivation] A sorted stream is the case MLAB handles exactly with one row (MLAB §4.1), so sorted particles consume the tail row and leave the other rows for meshes.
- **Blended OIT per particle system, systems coarsely sorted.** "many video games use multiple particle systems and hair systems per scene and submit each in its own draw call. In this case, one can coarsely sort entire systems on the GPU and then make one transparent rendering and compositing pass per system. Within that pass, depth-weighted blended OIT precludes the need for sorting individual particles or hair. Because the depth extent of the individual system is small and known, in this case one can tune a very effective depth weighting function." (WBOIT p. 132). Motivation: exact per-fragment ordering of coarse particle models pops, "A temporally coherent result, such as the one produced by any of the blended OIT methods, is preferable." (WBOIT §2, p. 125).
- **Tail accumulation (hybrid transparency).** HT keeps the nearest layers and puts the overflow into "accumulated color (30 bit), accumulated alpha (16 bit) and fragment count (16 bit)" (MLAB §4.2, describing the authors' HT implementation). The MLAB authors found it weaker for particles: "HT uses a single average term to represent the tail of the transmittance curve and is therefore unable to handle scenarios where several thousand particles contribute to the same region of the image" (MLAB §5.1.1). Second-hand for HT itself.
- **Function-fitting methods are the ones designed for media.** MBOIT: "work well for participating media as well as transparent surfaces" (abstract); "Its ability to deal with complicated transparent models and participating media simultaneously is unmatched by earlier techniques" (MBOIT §8); Figure 1 renders 49 million fragments with particle clouds. Fourier bases suit smoke but not thin surfaces (AT §2, §5.1.1). Wavelet transparency reports "comparable image quality to reference A-buffering for challenging cases such as smoke coverage" and that with particles "MLAB4 underperforms on coverage and WBOIT fails badly" (WAVELET abstract, §4.2). Both need two passes over transparent geometry (MBOIT §7.3; WAVELET §5: "must make two passes over transparent geometry per frame"; WAVELET §2.1 actually lists three geometry passes: depth bounds, coefficients, shading).
- **Low-resolution particles.** "For surfaces such as fog particles that lack fine detail, the second stage can be performed at low resolution. We then upsample the results with a bilateral filter" (PHENOM §3); with blended OIT "perform the coverage normalization process before applying upsampling weights" or "the edges of volumes will be too dark" (WBOIT §3.4.2).
- **AT** handled 312-663 fragments per pixel with 16-24 nodes but only in an unbounded-memory prototype (AT Fig. 1, §4.1), and darkens particle scenes (MLAB §5.1.1).
- A primary source for "phenomenological OIT" exists (PHENOM, I3D 2016; extended TVCG 2017 not read) and for "wavelet OIT" exists only as an arXiv preprint (WAVELET).

## 9. Verification of the repository references

Repository text checked: `docs/RESEARCH_REFERENCES.md` lines 93-94, 164-165, 182; `docs/ROADMAP.md` line 802 (OPT-7.6: "MLAB con raster order group [R57] per il vetro, OIT a momenti [R58] per le particelle"), line 794 ("Letture: [R49]–[R58]"), line 605 ("senza imporre il 90% quando aumenta la contesa [R91]").

| Ref | Exists? | Citation in the repository | Verdict |
|---|---|---|---|
| R57 | Yes | "M. Salvi, K. Vaidyanathan, *Multi-Layer Alpha Blending*, I3D 2014." (no URL) | Correct (Crossref: I3D '14, pp. 151-158, DOI 10.1145/2556700.2556705). Missing: DOI/URL. Content read from the authors' preprint only. |
| R58 | Yes | "C. Münstermann et al., *Moment-Based Order-Independent Transparency*, I3D 2018." (no URL) | Substantially correct. Precise venue: Proc. ACM Comput. Graph. Interact. Tech. 1(1), Article 7, May 2018 (the I3D 2018 papers issue), DOI 10.1145/3203206; authors Münstermann, Krumpen, Klein, Peters. Missing: DOI/URL. |
| R90 | Yes | Apple, "Discover Metal 4", `https://developer.apple.com/videos/play/wwdc2025/205/` | Correct: page title "Discover Metal 4 - WWDC25". The transcript covers `MTL4CommandAllocator`, residency sets, placement sparse resources and the barrier API, as the entry says. It contains no statement about imageblocks, tile shaders, tile memory or raster order groups (text search: 0 matches), so it is not evidence for F16 either way. |
| R91 | Yes | Apple, "Boost your graphics performance with the M5 and A19 GPUs", `https://developer.apple.com/videos/play/tech-talks/111431/` | Correct: page title matches. The transcript covers second-generation dynamic caching, the occupancy management unit and the "occupancy target" counter, and automatic compression of compute-shader texture writes, as the entry says; marketing ratios ("two x faster math", "30% more bandwidth") are present. No "90%" figure occurs in the transcript text (the percentages near occupancy are 100% and 0%): if the "90%" in ROADMAP line 605 is meant as a number from R91, it is not in the transcript (it may be a slide or the project's own number: UNVERIFIED). No imageblock/raster order group content. |
| R108 | Yes | Apple, "Metal Feature Set Tables", `https://developer.apple.com/metal/capabilities/` | Correct: the URL serves the PDF "Metal Feature Set Tables" (18 pages, footer dated October 23, 2026, columns up to Apple11 / M6-series). It is the primary source for the F16 limits quoted in section 5.1. |

Does R57/R58 say what ROADMAP line 802 claims?

1. "MLAB con raster order group [R57]": **the paper does not mention raster order groups** (it predates them). It requires that "the entire per-pixel data structure must be updated atomically" and "in a well-defined order", and uses Intel pixel synchronization or framebuffer fetch (MLAB §4). The mapping to Metal raster order groups is supported by Apple's own material (Tech Talks 604-605), not by R57. Suggested wording: cite R57 for the algorithm and an Apple source (APPLE-TBDR or Tech Talk 605) for the raster order group mechanism.
2. "per il vetro" (for glass): R57 stores a SCALAR transmittance per layer (MLAB §4.2) and never discusses tinted/coloured transmission or refraction. Its glass-like test content is alpha-blended geometry (TEAPOTS, PWRPLANT). Using MLAB for tinted glass (F16.2 "assorbimento") is an extension beyond R57 (section 6).
3. R57 does not prescribe a layer count for tile memory; its numbers are 2 or 4 rows of 8 bytes with 8-bit LDR colour and 32-bit depth (MLAB §4.2, Fig. 1). HDR layer formats are not covered.
4. "OIT a momenti [R58] per le particelle": consistent with the paper's claims for participating media (MBOIT abstract, §8). Not stated in the roadmap line but essential: R58 needs **two passes over all transparent geometry** (MBOIT §3.1, §7.3), stores 80-288 bits of moments plus a colour accumulation target (Table 1), blurs intersections (§7.1) and has nothing about tile memory. Under the roadmap heading "Trasparenze nella tile" this is an inference of the project, not a claim of R58.
5. Side note on ROADMAP line 718 ("strumenti TBDR che il desktop non ha"): ordered per-pixel access exists on desktop too (MBOIT §7 used Direct3D 11.3 "rasterizer ordered views" on a GTX 1080 Ti; MLAB §4 used Intel pixel synchronization on Iris Pro 5200). What desktop lacks is the tile memory/imageblock storage, not the ordering primitive.
6. The Apple OIT sample is a drop-the-farthest k-buffer, not MLAB (section 5.1). Any plan text that calls the Apple sample "MLAB" would be wrong; no such text was found in the lines checked.

## 10. Comparison table

Columns: published memory per pixel (as stated in the source); passes over transparent geometry; order dependence; error behaviour; fit in a fixed on-tile budget of 24 or 56 bytes per pixel. Fits are [own derivation] unless a source is given; they count only the OIT state, assume the final colour/depth attachments are stored separately, and do not account for alignment/padding rules of imageblocks, which must be measured.

| Technique | Bytes per pixel (published) | Passes over transparent geometry | Order dependence | Error behaviour | 24 B on-tile | 56 B on-tile |
|---|---|---|---|---|---|---|
| A-buffer (reference) | Unbounded; "12 bytes per fragment" in the MLAB/AT prototypes (MLAB Table 1) | 1 capture + per-pixel sort/resolve (AT §4.1) | None (AT §2) | Exact | No (unbounded) [own derivation] | No [own derivation] |
| MLAB, m layers | 8·m: RGB8 premultiplied colour + T8 + depth32 per row; 16 or 32 B in the paper (MLAB §4.2, Fig. 1). 20 B / 40 B (2 / 4 layers) with 16-bit colour and 16-bit depth (MBOIT Table 1). 16 B on Mali PLS for 2 or 3 layers (ARM-TLS slide 20) | 1 (MLAB §2), plus a per-pixel resolve | Weak: none while fragments ≤ m; order-dependent above (MLAB §4, §5.3) | Exact below m; merge is lossless for existing content, later fragments falling between merged rows are wrong (MLAB §4.1); background transmittance always exact [own derivation from Eq. 6, 8]; no bound, visual evaluation only (MLAB §5.1) | 3 layers of the paper's 8 B rows; 4 layers at 6 B (RGBA8 + 16-bit depth, the Apple sample's footprint); 2 layers with RGBA16F + 16-bit depth (10 B) [own derivation] | 7 layers at 8 B; 9 at 6 B; 5 at 10 B (RGBA16F + depth16); 4 at 14 B (RGB16F colour + RGB16F transmittance + depth16) [own derivation] |
| AT, N nodes | Not stated per node; prototype is unbounded (72.6-174.6 MB at 720p, AT Table 1); 128 bits for 4 nodes in MBOIT Table 1 | 2 (AT §4), or 1 capture + full-screen resolve in the prototype (AT §4.1) | Weak (MBOIT §2); "negligible sensitivity ... more than ~8 nodes" (AT §5.1) | Biased underestimate of transmittance, darkening (AT §3.2; MLAB §5.1.1); total transmittance exact (AT §3.2); no bound | 4 nodes (16 B) + a colour accumulation target [own derivation from MBOIT Table 1] | 8 nodes (32 B) + accumulation [own derivation] |
| k nearest, overflow dropped (Apple sample) | 4 × (RGBA8 + half depth) = 24 B [own derivation from APPLE-OIT listings] | 1 + full-screen blend (APPLE-OIT) | None for the kept set [own derivation] | Overflow fragments vanish, "technically incorrect result" (APPLE-OIT); no tail, so the background is under-attenuated [own derivation] | Yes, exactly the sample (4 layers) | 9 layers at 6 B [own derivation] |
| Hybrid transparency (k nearest + tail) | 8·(m−1) + 8 B tail in the MLAB authors' implementation (MLAB §4.2) | 2 in the original, 1 with ordered access (MLAB §4; second-hand) | None (MLAB §4; MBOIT §2; second-hand) | Overflow goes to an averaged tail, error grows with many surfaces (MLAB §4.1, §5.1.1; MBOIT §2); second-hand | 2 layers + tail [own derivation] | 6 layers + tail [own derivation] |
| WBOIT | "3 to 5 additional scalars in one or two textures" (WBOIT §2); RGBA16F accum + 1-channel revealage ≈ 9 B [own derivation] | 1 + full-screen composite (WBOIT §3.3, Listing 3) | None (commutative; WBOIT §2) | Background coverage exact, colour is a weighted average with tuned weights (WBOIT §3.4); fails with clustered, differently coloured surfaces over large depth ranges (§3.4.1); saturates "after about 20 layers close to the camera" in 16-bit float (p. 129) | Yes (≈9 B) [own derivation] | Yes [own derivation] |
| Phenomenological (WBOIT + RGB transmission, diffusion, refraction) | 112 bits (14 B) full, 88 bits (11 B) α-only (PHENOM §7) | 1 + resolve (PHENOM §3) | None (PHENOM abstract) | Background modulation by β exact; transparent surfaces do not tint each other, fixed by a 50% hue heuristic (PHENOM §5) | Yes (14 B) [own derivation] | Yes [own derivation] |
| MBOIT, 4 power moments | 80 bits (16-bit) or 160 bits (float32), plus colour accumulation (MBOIT Table 1) | 2 (MBOIT §3.1, §7.3) + composite | None (MBOIT abstract, §1) | Smooth, no popping; surfaces "occluded by nearby surfaces in the background", blurred intersections, biasing needed (MBOIT §4.1, §7.1); no colour bound | 10 B + RGBA16F accumulation 8 B = 18 B, 16-bit variant only (needs read-modify-write, §4.1) [own derivation] | Yes, both variants (20 B + 8 B) [own derivation] |
| MBOIT, 6 power moments | 112 or 224 bits + accumulation (MBOIT Table 1) | 2 + composite | None | "a good tradeoff between quality and cost" (MBOIT §8); leaking where differently coloured surfaces are close (§7.1) | 14 B + 8 B = 22 B, 16-bit only [own derivation] | Yes, both (28 B + 8 B = 36 B) [own derivation] |
| MBOIT, 3 / 4 trigonometric moments | 112 or 224 / 144 or 288 bits + accumulation (MBOIT Table 1) | 2 + composite | None | Most robust variants, highest arithmetic cost (MBOIT §5.3, §7.3, §8) | 3 trig 16-bit: 22 B; 4 trig 16-bit: 26 B does not fit [own derivation] | 3 trig float32: 36 B fits; 4 trig float32: 36 B + 8 B = 44 B fits [own derivation] |
| Wavelet transparency, rank N | 2^(N+1) coefficients per channel in E5B9G9R9 words: 64 B for rank 3 (WAVELET §2.3.1) | 3 geometry passes: depth bounds, coefficients, shading (WAVELET §2.1) | None; not shift invariant along depth (WAVELET §5) | "indistinguishable from the A-buffer" for glass steps in the authors' tests (WAVELET §4.2); perceptual evaluation only, preprint | Rank 1: 16 B + RGBA16F accumulation 8 B = 24 B, borderline; rank 2: 32 B does not fit [own derivation from §2.3.1] | Rank 2: 32 B + accumulation fits; rank 3: 64 B does not [own derivation] |

Reading of the table for F16 [own derivation; a planning aid, not a measured result]:

- With 24 B, MLAB has at most 3 to 4 LDR layers (the range ARM and Apple shipped in samples: 2-3 layers in 16 B on Mali, 4 dropped-overflow layers in 24 B on Apple) or 2 HDR layers (RGBA16F + depth16). With RGB transmittance per layer: 3 LDR layers (RGB8 colour + RGB8 transmittance + depth16 = 8 B) or 2 HDR layers (for example a 32-bit packed HDR colour + RGB8 transmittance + depth16 ≈ 10 B).
- With 56 B, MLAB reaches 5 HDR layers or 4 layers with RGB transmittance; MBOIT with 6 power moments in float32 also fits, at the price of a second geometry pass.
- The only techniques whose published form gives the same image for any order at ANY depth complexity are the blended and function-fitting ones (WBOIT/phenomenological, MBOIT, wavelet); MLAB gives it only below the layer limit (section 7).

## 11. Open items and limits of this research

- MLAB was read from the authors' preprint, not the ACM version of record.
- The Hybrid Transparency paper, the TVCG 2017 "Phenomenological Transparency" paper, the MBOIT supplementary document (bias values, 8-moment code, extra timings) and "Colored Stochastic Shadow Maps" (McGuire and Enderton 2011) were not read.
- WBOIT Eq. 7-10 and the long classification table in WYMAN were read from linearised PDF text; check the rendered pages before copying formulas or table cells.
- Apple's sample project archive was not downloaded; only the documentation page and its embedded listings were read.
- No Qualcomm source was found; Imagination and the 2021 ARM blog were read only through an automated page summary.
- All byte-budget fits are arithmetic on published formats; imageblock packing, alignment and the 8-byte overhead are device behaviour to be measured (B-15), not literature facts.
