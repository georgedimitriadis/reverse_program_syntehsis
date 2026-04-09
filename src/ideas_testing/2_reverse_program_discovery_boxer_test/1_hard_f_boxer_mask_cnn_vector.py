
"""
BoxeR (mask) + CNN (vector) trained with CMA-ES for grid transformations.

Mask model (BoxeR - Box-Attention Transformer):
    Input:  32x32x11 one-hot encoded grid
    Embed:  linear 11 -> d_model + fixed sinusoidal 2D positional encoding
    Attn:   box-attention with n_heads heads, each attending within a
            learned rectangular region sampled via bilinear interpolation
    Output: linear -> sigmoid -> 32x32 mask probabilities

Vector model (CNN):
    Input:  32x32x11 one-hot encoded grid
    Conv:   3x3 kernel, 2 filters, same padding, ReLU
    Output: global avg pool -> linear -> tanh*32 -> 2D translation vector

f (hard): copy grid, black out masked source pixels, paste at translated coords

Fitness: proportion of correct pixels among those with value > 1 in either
         the predicted or target grid. Squared to amplify near-perfect signal.
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
import cma

from visualization.visualize_data import plot_pixels

# ============================================================
# Constants
# ============================================================

NUM_COLORS = 11
GRID_SIZE = 32
TOTAL_PIXELS = GRID_SIZE * GRID_SIZE

# BoxeR hyperparameters
D_MODEL = 8
N_HEADS = 2
D_HEAD = D_MODEL // N_HEADS  # 4
BOX_GRID = 4  # 4x4 = 16 sample points per box
BOX_K2 = BOX_GRID * BOX_GRID

# Parameter shapes
BOXER_PARAM_SHAPES = {
    "embed_w": (NUM_COLORS, D_MODEL),   # 88
    "embed_b": (D_MODEL,),               # 8
    "box_params": (N_HEADS, 4),           # 8   (cy, cx, h, w per head)
    "W_q": (D_MODEL, D_MODEL),           # 64
    "W_k": (D_MODEL, D_MODEL),           # 64
    "W_v": (D_MODEL, D_MODEL),           # 64
    "W_o": (D_MODEL, D_MODEL),           # 64
    "mask_w": (D_MODEL, 1),              # 8
    "mask_b": (1,),                       # 1
}

VEC_PARAM_SHAPES = {
    "conv_w": (3, 3, NUM_COLORS, 2),     # 198
    "conv_b": (2,),                       # 2
    "vec_w": (2, 2),                      # 4
    "vec_b": (2,),                        # 2
}

N_BOXER_PARAMS = sum(int(np.prod(s)) for s in BOXER_PARAM_SHAPES.values())
N_VEC_PARAMS = sum(int(np.prod(s)) for s in VEC_PARAM_SHAPES.values())
N_PARAMS = N_BOXER_PARAMS + N_VEC_PARAMS


# ============================================================
# Fixed sinusoidal 2D positional encoding
# ============================================================

def _make_pos_encoding(grid_size, d_model):
    """Create fixed sin/cos positional encoding for a 2D grid."""
    pe = np.zeros((grid_size, grid_size, d_model))
    y_norm = np.arange(grid_size)[:, None] / grid_size  # (H, 1)
    x_norm = np.arange(grid_size)[None, :] / grid_size  # (1, W)
    n_freq = d_model // 4
    for i in range(n_freq):
        freq = (i + 1) * np.pi
        pe[:, :, 4 * i]     = np.sin(y_norm * freq) * np.ones((1, grid_size))
        pe[:, :, 4 * i + 1] = np.cos(y_norm * freq) * np.ones((1, grid_size))
        pe[:, :, 4 * i + 2] = np.ones((grid_size, 1)) * np.sin(x_norm * freq)
        pe[:, :, 4 * i + 3] = np.ones((grid_size, 1)) * np.cos(x_norm * freq)
    return jnp.array(pe)

POS_ENCODING = _make_pos_encoding(GRID_SIZE, D_MODEL)


# ============================================================
# 1. Parameter handling
# ============================================================

def flat_to_params(flat):
    """Split flat vector into BoxeR params dict and vector-CNN params dict."""
    bp, vp = {}, {}
    idx = 0
    for name, shape in BOXER_PARAM_SHAPES.items():
        size = int(np.prod(shape))
        bp[name] = jnp.reshape(flat[idx : idx + size], shape)
        idx += size
    for name, shape in VEC_PARAM_SHAPES.items():
        size = int(np.prod(shape))
        vp[name] = jnp.reshape(flat[idx : idx + size], shape)
        idx += size
    return bp, vp


def one_hot_encode(grid):
    """Encode (32, 32) integer grid to (32, 32, 11) one-hot."""
    return jnp.eye(NUM_COLORS)[grid]


# ============================================================
# 2. BoxeR mask model
# ============================================================

def _bilinear_sample(feature_map, y_coords, x_coords):
    """
    Sample from a (H, W, D) feature map at continuous (y, x) coordinates.

    Args:
        feature_map: (H, W, D)
        y_coords:    (N,) float
        x_coords:    (N,) float

    Returns:
        (N, D) sampled feature vectors
    """
    H, W, _ = feature_map.shape
    y = jnp.clip(y_coords, 0.0, H - 1.001)
    x = jnp.clip(x_coords, 0.0, W - 1.001)

    y0 = jnp.floor(y).astype(jnp.int32)
    x0 = jnp.floor(x).astype(jnp.int32)
    y1 = jnp.minimum(y0 + 1, H - 1)
    x1 = jnp.minimum(x0 + 1, W - 1)

    wy = y - y0.astype(jnp.float32)
    wx = x - x0.astype(jnp.float32)

    return (
        feature_map[y0, x0] * ((1 - wy) * (1 - wx))[:, None]
        + feature_map[y1, x0] * (wy * (1 - wx))[:, None]
        + feature_map[y0, x1] * ((1 - wy) * wx)[:, None]
        + feature_map[y1, x1] * (wy * wx)[:, None]
    )


@jax.jit
def boxer_forward(flat_params, x_onehot):
    """
    BoxeR forward pass producing a 32x32 mask.

    Each attention head learns a rectangular box region. Features within
    that box are sampled via bilinear interpolation on a regular grid.
    Each pixel query attends only to the sampled key/value features
    from that head's box.

    Args:
        flat_params: (N_PARAMS,) flat parameter vector
        x_onehot:    (32, 32, 11)

    Returns:
        mask_probs: (32, 32) values in [0, 1]
    """
    bp, _ = flat_to_params(flat_params)
    H, W = GRID_SIZE, GRID_SIZE

    # --- Embedding + positional encoding ---
    features = x_onehot @ bp["embed_w"] + bp["embed_b"]  # (H, W, D_MODEL)
    features = features + POS_ENCODING

    # --- Parse box parameters ---
    # Each head has (cy, cx, h, w) mapped to grid coordinates
    box_raw = bp["box_params"]  # (N_HEADS, 4)
    cy = jax.nn.sigmoid(box_raw[:, 0]) * H
    cx = jax.nn.sigmoid(box_raw[:, 1]) * W
    bh = jax.nn.sigmoid(box_raw[:, 2]) * H + 1.0  # minimum box size 1
    bw = jax.nn.sigmoid(box_raw[:, 3]) * W + 1.0

    # --- Create sample grids within each box ---
    grid_1d = jnp.linspace(-0.5, 0.5, BOX_GRID)
    gy, gx = jnp.meshgrid(grid_1d, grid_1d, indexing="ij")
    gy = gy.flatten()  # (K²,)
    gx = gx.flatten()

    # Sample coordinates per head: (N_HEADS, K²)
    sample_y = cy[:, None] + gy[None, :] * bh[:, None]
    sample_x = cx[:, None] + gx[None, :] * bw[:, None]

    # --- Compute queries for all pixels ---
    flat_feat = features.reshape(-1, D_MODEL)  # (HW, D)
    Q_all = (flat_feat @ bp["W_q"]).reshape(-1, N_HEADS, D_HEAD)  # (HW, nh, dh)

    # --- Box-attention per head ---
    head_outputs = []
    for h_idx in range(N_HEADS):
        # Sample features within this head's box
        sampled = _bilinear_sample(
            features, sample_y[h_idx], sample_x[h_idx]
        )  # (K², D_MODEL)

        # Project to keys and values, take this head's slice
        K_h = (sampled @ bp["W_k"]).reshape(BOX_K2, N_HEADS, D_HEAD)[:, h_idx, :]
        V_h = (sampled @ bp["W_v"]).reshape(BOX_K2, N_HEADS, D_HEAD)[:, h_idx, :]
        Q_h = Q_all[:, h_idx, :]  # (HW, D_HEAD)

        # Scaled dot-product attention
        attn_logits = (Q_h @ K_h.T) / jnp.sqrt(D_HEAD).astype(jnp.float32)
        attn_weights = jax.nn.softmax(attn_logits, axis=-1)  # (HW, K²)
        head_outputs.append(attn_weights @ V_h)  # (HW, D_HEAD)

    # --- Concatenate heads and project ---
    concat = jnp.concatenate(head_outputs, axis=-1)  # (HW, D_MODEL)
    updated = concat @ bp["W_o"]  # (HW, D_MODEL)

    # Residual connection
    updated = flat_feat + updated
    updated = updated.reshape(H, W, D_MODEL)

    # --- Mask output head ---
    mask_logits = (updated @ bp["mask_w"]).squeeze(-1) + bp["mask_b"][0]
    mask_probs = jax.nn.sigmoid(mask_logits)  # (H, W)

    return mask_probs


# ============================================================
# 3. CNN vector model
# ============================================================

@jax.jit
def vec_forward(flat_params, x_onehot):
    """
    CNN forward pass producing a 2D translation vector.

    Args:
        flat_params: (N_PARAMS,) flat parameter vector
        x_onehot:    (32, 32, 11)

    Returns:
        vector: (2,) real-valued in [-32, 32]
    """
    _, vp = flat_to_params(flat_params)
    x = x_onehot[None, ...]  # (1, 32, 32, 11)

    h = lax.conv_general_dilated(
        x, vp["conv_w"],
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    h = jax.nn.relu(h + vp["conv_b"])  # (1, 32, 32, 2)

    pooled = jnp.mean(h[0], axis=(0, 1))  # (2,)
    vector = jnp.tanh(pooled @ vp["vec_w"] + vp["vec_b"]) * 32.0

    return vector


@jax.jit
def forward(flat_params, x_onehot):
    """Combined forward pass returning mask and vector."""
    mask_probs = boxer_forward(flat_params, x_onehot)
    vector = vec_forward(flat_params, x_onehot)
    return mask_probs, vector


# ============================================================
# 4. Hard f and discretisation
# ============================================================

def discretise_outputs(mask_probs, vector):
    """Convert soft CNN outputs to hard mask and integer vector."""
    binary_mask = (np.asarray(mask_probs) > 0.5).astype(np.int32)
    int_vector = np.clip(np.round(np.asarray(vector)), -32, 32).astype(np.int32)
    return binary_mask, int_vector


def hard_f(input_grid, binary_mask, int_vector):
    """
    Copy the grid, black out masked pixels at their original positions,
    and paste their original values at the translated coordinates.

    Args:
        input_grid:  (32, 32) int array, values 0-10
        binary_mask: (32, 32) binary array (1 = selected)
        int_vector:  (2,) int array [dy, dx]

    Returns:
        (32, 32) int output grid
    """
    dy, dx = int(int_vector[0]), int(int_vector[1])
    output = input_grid.copy()

    src_y, src_x = np.where(binary_mask)
    original_values = input_grid[src_y, src_x]

    # Black out source positions (1 = black)
    output[src_y, src_x] = 1

    # Paste at translated positions
    dst_y = src_y + dy
    dst_x = src_x + dx
    valid = (
        (dst_y >= 0) & (dst_y < GRID_SIZE)
        & (dst_x >= 0) & (dst_x < GRID_SIZE)
    )
    output[dst_y[valid], dst_x[valid]] = original_values[valid]

    return output


# ============================================================
# 5. Data augmentation
# ============================================================

def augment_color_permutations(input_grid, target_grid, rng, n_perms):
    """Generate augmented pairs by permuting colors 2-10, keeping 0 and 1 fixed."""
    pairs = [(input_grid.copy(), target_grid.copy())]
    for _ in range(n_perms):
        perm = np.arange(NUM_COLORS)
        perm[2:] = rng.permutation(np.arange(2, NUM_COLORS))
        pairs.append((perm[input_grid], perm[target_grid]))
    return pairs


def augment_rotations(input_grid, target_grid):
    """Generate 8 pairs from 4 rotations x 2 reflections."""
    pairs = []
    for k in range(4):
        ri = np.rot90(input_grid, k)
        rt = np.rot90(target_grid, k)
        pairs.append((ri.copy(), rt.copy()))
        pairs.append((np.fliplr(ri).copy(), np.fliplr(rt).copy()))
    return pairs


def build_augmented_dataset(examples, rng, n_color_perms=100, use_rotations=False):
    """Expand examples via color permutations and optional rotations."""
    augmented = []
    for inp, tgt in examples:
        base_pairs = augment_rotations(inp, tgt) if use_rotations else [(inp, tgt)]
        for bi, bt in base_pairs:
            augmented.extend(augment_color_permutations(bi, bt, rng, n_color_perms))
    return augmented


# ============================================================
# 6. Fitness and validation
# ============================================================

def evaluate_single(flat_params, input_grid, target_grid, validate=False):
    """
    Run hard pipeline and count correct pixels among interesting ones.

    A pixel is "interesting" if its value is > 1 in either the predicted
    or the target grid. Returns (n_correct, n_interesting).
    """
    x_oh = one_hot_encode(input_grid)
    mask_probs, vector = forward(flat_params, x_oh)
    binary_mask, int_vector = discretise_outputs(mask_probs, vector)
    predicted = hard_f(np.asarray(input_grid), binary_mask, int_vector)

    pred = np.asarray(predicted)
    tgt = np.asarray(target_grid)

    interesting = (pred > 1) | (tgt > 1)
    n_interesting = max(int(np.sum(interesting)), 1)
    n_correct = int(np.sum((pred == tgt) & interesting))
    if validate:
        print(f'Vector: {vector}')
        plot_pixels(binary_mask, save='mask.pdf', show_interactive=False)
        plot_pixels(predicted, save='predicted.pdf', show_interactive=False)
    return n_correct, n_interesting


def fitness(flat_params, dataset, sample_size=None, rng=None):
    """
    Hard fitness for CMA-ES (to be minimised).

    Negative squared proportion of correct interesting pixels.
    """
    if sample_size and sample_size < len(dataset) and rng is not None:
        indices = rng.choice(len(dataset), sample_size, replace=False)
        subset = [dataset[i] for i in indices]
    else:
        subset = dataset

    jax_params = jnp.array(flat_params)
    total_correct = 0
    total_interesting = 0
    for inp, tgt in subset:
        nc, ni = evaluate_single(jax_params, inp, tgt)
        total_correct += nc
        total_interesting += ni

    proportion = total_correct / max(total_interesting, 1)
    return -(proportion ** 2)


def validate(flat_params, examples):
    """
    Check exact match on original (non-augmented) examples.

    Returns (n_solved, n_total, pixel_counts, interesting_counts).
    """
    results = [evaluate_single(flat_params, inp, tgt, validate=True) for inp, tgt in examples]
    pixel_counts = [r[0] for r in results]
    interesting_counts = [r[1] for r in results]
    n_solved = sum(1 for nc, ni in results if nc == ni)
    return n_solved, len(examples), pixel_counts, interesting_counts


# ============================================================
# 7. CMA-ES training loop with bipop restarts
# ============================================================

def train(
    examples,
    use_rotations=False,
    n_color_perms=100,
    eval_sample_size=200,
    max_generations=2000,
    sigma0=1.0,
    seed=42,
    log_every=50,
    popsize_factor=3,
    max_restarts=9,
):
    """
    Train BoxeR + CNN using CMA-ES with bipop restarts.

    Returns (best_params, best_fitness).
    """
    rng = np.random.default_rng(seed)

    # --- Build augmented dataset ---
    print("Building augmented dataset...")
    dataset = build_augmented_dataset(examples, rng, n_color_perms, use_rotations)
    print(f"  Original examples:  {len(examples)}")
    print(f"  Augmented pairs:    {len(dataset)}")
    print(f"  BoxeR params:       {N_BOXER_PARAMS}")
    print(f"  Vector CNN params:  {N_VEC_PARAMS}")
    print(f"  Total params:       {N_PARAMS}")

    def objective(x):
        return fitness(x, dataset, eval_sample_size, rng)

    default_popsize = 4 + int(3 * np.log(N_PARAMS))
    popsize = default_popsize * popsize_factor

    print(f"  Population size:    {popsize}")
    print(f"  Initial sigma:      {sigma0}")
    print(f"  Max restarts:       {max_restarts}")
    print(f"\nStarting optimisation...\n")

    best_ever_fitness = float("inf")
    best_ever_params = None

    for restart in range(max_restarts + 1):
        # Bipop: alternate large-population exploration / small-population refinement
        if restart == 0:
            cur_popsize = popsize
            cur_sigma = sigma0
        elif restart % 2 == 1:
            cur_popsize = popsize * 2
            cur_sigma = sigma0 * 2.0
        else:
            cur_popsize = max(popsize // 2, default_popsize)
            cur_sigma = sigma0 * 0.5

        # Init: near best-known (refinement) or random (exploration)
        if best_ever_params is not None and restart % 2 == 0:
            x0 = best_ever_params + rng.normal(0, 0.1, N_PARAMS)
        else:
            x0 = rng.normal(0, 0.3, N_PARAMS)

        es = cma.CMAEvolutionStrategy(x0.tolist(), cur_sigma, {
            "seed": seed + restart,
            "maxiter": max_generations,
            "popsize": cur_popsize,
            "tolfun": 1e-11,
            "tolx": 1e-11,
            "verbose": -1,
        })

        print(f"--- Restart {restart} | popsize={cur_popsize} | "
              f"sigma={cur_sigma:.2f} ---")

        generation = 0
        while not es.stop():
            candidates = es.ask()
            fitnesses = [objective(c) for c in candidates]
            es.tell(candidates, fitnesses)

            gen_best_idx = int(np.argmin(fitnesses))
            if fitnesses[gen_best_idx] < best_ever_fitness:
                best_ever_fitness = fitnesses[gen_best_idx]
                best_ever_params = np.array(candidates[gen_best_idx])

            if generation % log_every == 0:
                n_solved, n_total, pix, ints = validate(
                    jnp.array(best_ever_params), examples
                )
                print(
                    f"  Gen {generation:5d} | "
                    f"Fitness {-best_ever_fitness:.6f} | "
                    f"Validation: {n_solved}/{n_total} exact | "
                    f"Correct/Interesting: {pix}/{ints}"
                )
                if n_solved == n_total:
                    print("\n*** All examples solved! ***")
                    return best_ever_params, best_ever_fitness

            generation += 1

        n_solved, n_total, pix, ints = validate(
            jnp.array(best_ever_params), examples
        )
        print(f"  Restart {restart} done | Correct/Interesting: {pix}/{ints}")
        if n_solved == n_total:
            print("\n*** All examples solved! ***")
            return best_ever_params, best_ever_fitness

    # --- Final report ---
    n_solved, n_total, pix, ints = validate(jnp.array(best_ever_params), examples)
    print(f"\nFinished all restarts.")
    print(f"Final validation: {n_solved}/{n_total} exact match")
    print(f"Correct/Interesting: {pix}/{ints}")

    return best_ever_params, best_ever_fitness


# ============================================================
# 8. Example usage
# ============================================================

if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # --- Create a synthetic task ---
    input_grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
    input_grid[:20, :20] = 1
    input_grid[4:8, 4:8] = 3
    input_grid[15:20, 15:20] = 7

    target_grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
    target_grid[:20, :20] = 1
    target_grid[7:11, 9:13] = 3
    target_grid[15:20, 15:20] = 7

    examples = [(input_grid, target_grid)]

    # --- Train ---
    best_params, best_fitness = train(
        examples,
        use_rotations=False,
        n_color_perms=200,
        eval_sample_size=100,
        max_generations=2000,
        sigma0=0.5,
        seed=42,
        popsize_factor=3,
        max_restarts=9,
    )

    # --- Inspect ---
    x_oh = one_hot_encode(examples[0][0])
    mask_probs, vector = forward(jnp.array(best_params), x_oh)
    binary_mask, int_vector = discretise_outputs(mask_probs, vector)

    print(f"\nLearned vector: {int_vector}  (expected: [3, 5])")
    print(f"Mask sum:       {binary_mask.sum()}  (expected: 16)")
    print(f"Mask covers color-3 block: {binary_mask[4:8, 4:8].sum()}/16")
    print(f"Mask covers distractor:    {binary_mask[15:20, 15:20].sum()}/25")