
"""
BoxeR model trained with backpropagation (Adam) for grid transformations.

Architecture:
    Input:  32x32 integer grid (values 0-10, one-hot encoded to 32x32x11)
    Embed:  linear 11 -> d_model + fixed sinusoidal 2D positional encoding
    Attn:   box-attention with 2 heads, each sampling a 5x5 grid (25 points)
            within a learned rectangular region
    Outputs:
        Mask:   linear -> sigmoid -> 32x32 mask probabilities
        Vector: global avg pool -> linear -> tanh*32 -> 2D translation vector

Training: soft f with bilinear interpolation, MSE on interesting pixels,
          optimised via Adam with gradient clipping.
Validation: hard f with exact pixel match.
"""

import numpy as np
import jax
import jax.numpy as jnp
import optax
from load_data import load_task_data_as_pixels
from visualization.visualize_data import plot_pixels

# ============================================================
# Constants
# ============================================================

NUM_COLORS = 11
GRID_SIZE = 32
TOTAL_PIXELS = GRID_SIZE * GRID_SIZE

D_MODEL = 8
N_HEADS = 2
D_HEAD = D_MODEL // N_HEADS  # 4
BOX_GRID = 5
BOX_K2 = BOX_GRID * BOX_GRID  # 25


# ============================================================
# Fixed components (positional encoding, sample grid)
# ============================================================

def _make_pos_encoding(grid_size, d_model):
    """Create fixed sin/cos positional encoding for a 2D grid."""
    pe = np.zeros((grid_size, grid_size, d_model))
    y_norm = np.arange(grid_size)[:, None] / grid_size
    x_norm = np.arange(grid_size)[None, :] / grid_size
    n_freq = d_model // 4
    for i in range(n_freq):
        freq = (i + 1) * np.pi
        pe[:, :, 4 * i]     = np.sin(y_norm * freq) * np.ones((1, grid_size))
        pe[:, :, 4 * i + 1] = np.cos(y_norm * freq) * np.ones((1, grid_size))
        pe[:, :, 4 * i + 2] = np.ones((grid_size, 1)) * np.sin(x_norm * freq)
        pe[:, :, 4 * i + 3] = np.ones((grid_size, 1)) * np.cos(x_norm * freq)
    return jnp.array(pe)

POS_ENCODING = _make_pos_encoding(GRID_SIZE, D_MODEL)

_grid_1d = jnp.linspace(-0.5, 0.5, BOX_GRID)
_gy, _gx = jnp.meshgrid(_grid_1d, _grid_1d, indexing="ij")
SAMPLE_OFFSETS_Y = _gy.flatten()  # (25,)
SAMPLE_OFFSETS_X = _gx.flatten()


# ============================================================
# 1. Parameter initialisation
# ============================================================

def init_params(rng_key):
    """Initialise BoxeR parameters as a pytree dict."""
    keys = jax.random.split(rng_key, 10)
    s = 0.1
    return {
        "embed_w": jax.random.normal(keys[0], (NUM_COLORS, D_MODEL)) * s,
        "embed_b": jnp.zeros(D_MODEL),
        "box_params": jax.random.normal(keys[1], (N_HEADS, 4)) * 0.5,
        "W_q": jax.random.normal(keys[2], (D_MODEL, D_MODEL)) * s,
        "W_k": jax.random.normal(keys[3], (D_MODEL, D_MODEL)) * s,
        "W_v": jax.random.normal(keys[4], (D_MODEL, D_MODEL)) * s,
        "W_o": jax.random.normal(keys[5], (D_MODEL, D_MODEL)) * s,
        "mask_w": jax.random.normal(keys[6], (D_MODEL, 1)) * s,
        "mask_b": jnp.zeros(1),
        # Small init for vector head to keep tanh in linear regime
        "vec_w": jax.random.normal(keys[7], (D_MODEL, 2)) * 0.01,
        "vec_b": jnp.zeros(2),
    }


def one_hot_encode(grid):
    """Encode (32, 32) integer grid to (32, 32, 11) one-hot."""
    return jnp.eye(NUM_COLORS)[grid]


# ============================================================
# 2. BoxeR forward pass
# ============================================================

def _bilinear_sample(feature_map, y_coords, x_coords):
    """
    Sample from (H, W, D) feature map at continuous (y, x) coordinates.

    Returns (N, D) sampled feature vectors.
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


def forward(params, x_onehot):
    """
    BoxeR forward pass producing mask probabilities and translation vector.

    Args:
        params:   dict of parameter arrays
        x_onehot: (32, 32, 11) one-hot encoded input grid

    Returns:
        mask_probs: (32, 32) values in [0, 1]
        vector:     (2,)     real-valued translation in [-32, 32]
    """
    p = params
    H, W = GRID_SIZE, GRID_SIZE

    # --- Embedding + positional encoding ---
    features = x_onehot @ p["embed_w"] + p["embed_b"]
    features = features + POS_ENCODING  # (H, W, D_MODEL)

    # --- Box parameters ---
    box_raw = p["box_params"]  # (N_HEADS, 4)
    cy = jax.nn.sigmoid(box_raw[:, 0]) * H
    cx = jax.nn.sigmoid(box_raw[:, 1]) * W
    bh = jax.nn.sigmoid(box_raw[:, 2]) * H + 1.0
    bw = jax.nn.sigmoid(box_raw[:, 3]) * W + 1.0

    # --- Queries for all pixels ---
    flat_feat = features.reshape(-1, D_MODEL)  # (HW, D_MODEL)
    Q_all = flat_feat @ p["W_q"]  # (HW, D_MODEL)

    # --- Box-attention per head ---
    head_outputs = []
    for h_idx in range(N_HEADS):
        sl = slice(h_idx * D_HEAD, (h_idx + 1) * D_HEAD)
        Q_h = Q_all[:, sl]  # (HW, D_HEAD)

        # Sample 5x5 grid within this head's box
        sample_y = cy[h_idx] + SAMPLE_OFFSETS_Y * bh[h_idx]
        sample_x = cx[h_idx] + SAMPLE_OFFSETS_X * bw[h_idx]

        sampled = _bilinear_sample(features, sample_y, sample_x)  # (25, D_MODEL)

        K_h = (sampled @ p["W_k"])[:, sl]  # (25, D_HEAD)
        V_h = (sampled @ p["W_v"])[:, sl]  # (25, D_HEAD)

        attn = (Q_h @ K_h.T) / jnp.sqrt(D_HEAD).astype(jnp.float32)
        attn = jax.nn.softmax(attn, axis=-1)  # (HW, 25)
        head_outputs.append(attn @ V_h)  # (HW, D_HEAD)

    # --- Concatenate heads, project, residual ---
    concat = jnp.concatenate(head_outputs, axis=-1)  # (HW, D_MODEL)
    updated = flat_feat + concat @ p["W_o"]  # (HW, D_MODEL)
    updated_2d = updated.reshape(H, W, D_MODEL)

    # --- Mask head ---
    mask_logits = (updated_2d @ p["mask_w"]).squeeze(-1) + p["mask_b"][0]
    mask_probs = jax.nn.sigmoid(mask_logits)  # (H, W)

    # --- Vector head: global average pool -> linear ---
    pooled = jnp.mean(updated, axis=0)  # (D_MODEL,)
    vector = jnp.tanh(pooled @ p["vec_w"] + p["vec_b"]) * 32.0  # (2,)

    return mask_probs, vector


# ============================================================
# 3. Soft f (differentiable translation)
# ============================================================

def soft_f(input_onehot, mask_probs, vector):
    """
    Soft version of hard_f using bilinear interpolation.

    Blacks out masked pixels (blends toward color 1) at source,
    translates and pastes via bilinear interpolation at destination.
    """
    black = jnp.zeros(NUM_COLORS).at[1].set(1.0)
    mask_3d = mask_probs[:, :, None]

    # Blend source positions toward black
    blacked_out = input_onehot * (1.0 - mask_3d) + black[None, None, :] * mask_3d

    # Extract masked content for translation
    masked_content = input_onehot * mask_3d

    # Bilinear interpolation for soft translation
    dy, dx = vector[0], vector[1]
    gy, gx = jnp.meshgrid(
        jnp.arange(GRID_SIZE, dtype=jnp.float32),
        jnp.arange(GRID_SIZE, dtype=jnp.float32),
        indexing="ij",
    )
    src_y = jnp.clip(gy - dy, 0.0, GRID_SIZE - 1.001)
    src_x = jnp.clip(gx - dx, 0.0, GRID_SIZE - 1.001)

    y0 = jnp.floor(src_y).astype(jnp.int32)
    x0 = jnp.floor(src_x).astype(jnp.int32)
    y1 = jnp.minimum(y0 + 1, GRID_SIZE - 1)
    x1 = jnp.minimum(x0 + 1, GRID_SIZE - 1)
    wy = src_y - y0.astype(jnp.float32)
    wx = src_x - x0.astype(jnp.float32)

    translated = (
        masked_content[y0, x0] * ((1 - wy) * (1 - wx))[:, :, None]
        + masked_content[y1, x0] * (wy * (1 - wx))[:, :, None]
        + masked_content[y0, x1] * ((1 - wy) * wx)[:, :, None]
        + masked_content[y1, x1] * (wy * wx)[:, :, None]
    )

    # Overlay: translated content replaces blacked-out base
    translated_strength = jnp.sum(translated, axis=-1, keepdims=True)
    output = blacked_out * (1.0 - translated_strength) + translated

    return output


# ============================================================
# 4. Hard f and discretisation (for validation)
# ============================================================

def discretise_outputs(mask_probs, vector):
    """Threshold mask at 0.5, round vector to integers."""
    binary_mask = (np.asarray(mask_probs) > 0.5).astype(np.int32)
    int_vector = np.clip(np.round(np.asarray(vector)), -32, 32).astype(np.int32)
    return binary_mask, int_vector


def hard_f(input_grid, binary_mask, int_vector):
    """
    Copy grid, black out masked source pixels (color 1),
    paste original values at translated coordinates.
    """
    dy, dx = int(int_vector[0]), int(int_vector[1])
    output = input_grid.copy()

    src_y, src_x = np.where(binary_mask)
    original_values = input_grid[src_y, src_x]
    output[src_y, src_x] = 1

    dst_y = src_y + dy
    dst_x = src_x + dx
    valid = (
        (dst_y >= 0) & (dst_y < GRID_SIZE)
        & (dst_x >= 0) & (dst_x < GRID_SIZE)
    )
    output[dst_y[valid], dst_x[valid]] = original_values[valid]

    return output


# ============================================================
# 5. Loss function
# ============================================================
'''
def single_loss(params, input_grid, target_grid, box_reg_weight=0.01):
    """
    Soft MSE loss on interesting pixels + box size regularisation.

    Ignores pixels where both predicted and target are background (0 or 1).
    Penalises large box areas to encourage the heads to use the smallest
    receptive fields that still solve the task.
    """
    input_oh = one_hot_encode(input_grid)
    target_oh = one_hot_encode(target_grid)
    mask_probs, vector = forward(params, input_oh)
    predicted_oh = soft_f(input_oh, mask_probs, vector)

    # Soft background detection
    target_bg = 0.99*(target_oh[:, :, 0] + target_oh[:, :, 1]) + 0.01*(jnp.sum(target_oh[:, :, 2:], axis=-1))
    #target_bg = jnp.sum(target_oh, axis=-1)
    #pred_bg = predicted_oh[:, :, 0] + predicted_oh[:, :, 1]
    #pred_bg = jnp.sum(predicted_oh, axis=-1)
    pred_bg = 0.99*(predicted_oh[:, :, 0] + predicted_oh[:, :, 1]) + 0.01*(jnp.sum(predicted_oh[:, :, 2:], axis=-1))
    both_bg = target_bg * pred_bg
    weight = 1.0 - both_bg

    pixel_errors = jnp.sum((predicted_oh - target_oh) ** 2, axis=-1)
    weighted_errors = weight * pixel_errors
    n_interesting = jnp.maximum(jnp.sum(weight), -1.0)
    recon_loss = jnp.sum(weighted_errors) / n_interesting

    # Box size regularisation: penalise normalised area of each head's box
    box_raw = params["box_params"]  # (N_HEADS, 4)
    bh = (jax.nn.sigmoid(box_raw[:, 2]) * GRID_SIZE + 1.0) / GRID_SIZE
    bw = (jax.nn.sigmoid(box_raw[:, 3]) * GRID_SIZE + 1.0) / GRID_SIZE
    box_area = bh * bw  # normalised area per head, ~0 to ~1
    box_reg = jnp.mean(box_area)

    return recon_loss + box_reg_weight * box_reg
'''
def single_loss(params, input_grid, target_grid, box_reg_weight=0.01, mask_reg_weight=0.1):
    """
    Soft MSE loss on interesting pixels + box size regularisation
    + mask regularisation penalising selection of unchanged background pixels.

    Ignores pixels where both predicted and target are background (0 or 1).
    Penalises large box areas to encourage small receptive fields.
    Penalises mask activation on pixels that are color 0 or 1 in the input
    and have the same value in the target (i.e. unchanged background).
    """
    input_oh = one_hot_encode(input_grid)
    target_oh = one_hot_encode(target_grid)
    mask_probs, vector = forward(params, input_oh)
    predicted_oh = soft_f(input_oh, mask_probs, vector)

    # Soft background detection
    target_bg = target_oh[:, :, 0] + target_oh[:, :, 1]
    pred_bg = predicted_oh[:, :, 0] + predicted_oh[:, :, 1]
    both_bg = target_bg * pred_bg
    weight = 1.0 - both_bg

    pixel_errors = jnp.sum((predicted_oh - target_oh) ** 2, axis=-1)
    weighted_errors = weight * pixel_errors
    n_interesting = jnp.maximum(jnp.sum(weight), 1.0)
    recon_loss = jnp.sum(weighted_errors) / n_interesting

    # Box size regularisation
    box_raw = params["box_params"]  # (N_HEADS, 4)
    bh = (jax.nn.sigmoid(box_raw[:, 2]) * GRID_SIZE + 1.0) / GRID_SIZE
    bw = (jax.nn.sigmoid(box_raw[:, 3]) * GRID_SIZE + 1.0) / GRID_SIZE
    box_area = bh * bw
    box_reg = jnp.mean(box_area)

    # Mask regularisation: penalise selecting background pixels that don't change
    # input_bg: 1.0 where input is color 0 or 1
    input_bg = input_oh[:, :, 0] + input_oh[:, :, 1]
    # unchanged: 1.0 where input and target have the same color
    unchanged = jnp.sum(input_oh * target_oh, axis=-1)
    # Penalty applies where pixel is background AND unchanged
    dont_mask = input_bg * unchanged  # (H, W), 1.0 for unchanged bg pixels
    mask_reg = jnp.mean(mask_probs * dont_mask)

    return recon_loss + box_reg_weight * box_reg + mask_reg_weight * mask_reg


def batch_loss_fn(params, batch_inputs, batch_targets, box_reg_weight, mask_reg_weight):
    """Average loss over a batch, vmapped for efficiency."""
    losses = jax.vmap(lambda i, t: single_loss(params, i, t, box_reg_weight, mask_reg_weight))(
        batch_inputs, batch_targets
    )
    return jnp.mean(losses)


# ============================================================
# 6. Validation
# ============================================================

def validate(params, examples):
    """
    Hard exact-match validation on original examples.

    Returns (n_solved, n_total, correct_counts, interesting_counts).
    """
    results = []
    for inp, tgt in examples:
        x_oh = one_hot_encode(inp)
        mask_probs, vector = forward(params, x_oh)
        binary_mask, int_vector = discretise_outputs(mask_probs, vector)
        predicted = hard_f(np.asarray(inp), binary_mask, int_vector)

        pred = np.asarray(predicted)
        tgt_np = np.asarray(tgt)

        interesting = (pred > -1) | (tgt_np > -1)
        n_interesting = max(int(np.sum(interesting)), 1)
        n_correct = int(np.sum((pred == tgt_np) & interesting))
        results.append((n_correct, n_interesting))

    print(f'Vector: {int_vector}')
    plot_pixels(binary_mask, save='mask.pdf', show_interactive=False)
    plot_pixels(predicted, save='predicted.pdf', show_interactive=False)

    pix = [r[0] for r in results]
    ints = [r[1] for r in results]
    n_solved = sum(1 for nc, ni in results if nc == ni)
    return n_solved, len(examples), pix, ints


# ============================================================
# 7. Data augmentation
# ============================================================

def augment_color_permutations(input_grid, target_grid, rng, n_perms):
    """Permute colors 2-10, keeping 0 and 1 fixed."""
    pairs = [(input_grid.copy(), target_grid.copy())]
    for _ in range(n_perms):
        perm = np.arange(NUM_COLORS)
        perm[2:] = rng.permutation(np.arange(2, NUM_COLORS))
        pairs.append((perm[input_grid], perm[target_grid]))
    return pairs


def augment_rotations(input_grid, target_grid):
    """4 rotations x 2 reflections = 8 pairs."""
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
        base = augment_rotations(inp, tgt) if use_rotations else [(inp, tgt)]
        for bi, bt in base:
            augmented.extend(augment_color_permutations(bi, bt, rng, n_color_perms))
    return augmented


# ============================================================
# 8. Training loop
# ============================================================

def train(
    examples,
    use_rotations=False,
    n_color_perms=100,
    batch_size=64,
    n_steps=2000,
    lr=1e-3,
    seed=42,
    log_every=100,
    box_reg_weight=0.01,
    mask_reg_weight=0.1
):
    """
    Train BoxeR via Adam with gradient clipping.

    Args:
        examples:       list of (input_grid, target_grid) pairs
        use_rotations:  augment with rotations/reflections
        n_color_perms:  color permutations per base example
        batch_size:     mini-batch size per step
        n_steps:        total optimisation steps
        lr:             learning rate
        seed:           random seed
        log_every:      steps between progress logs
        box_reg_weight: The regularisation weight for the size of the heads
        mask_reg_weight:The regularisation weight for punishing background selection
    Returns:
        Trained parameter dict.
    """
    rng = np.random.default_rng(seed)
    jax_key = jax.random.PRNGKey(seed)

    # --- Build augmented dataset ---
    print("Building augmented dataset...")
    dataset = build_augmented_dataset(examples, rng, n_color_perms, use_rotations)
    all_inputs = jnp.array([inp for inp, _ in dataset])
    all_targets = jnp.array([tgt for _, tgt in dataset])
    n_data = len(dataset)
    print(f"  Original: {len(examples)}, Augmented: {n_data}")

    # --- Initialise ---
    params = init_params(jax_key)
    n_params = sum(p.size for p in jax.tree.leaves(params))
    print(f"  Parameters: {n_params}")

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(lr),
    )
    opt_state = optimizer.init(params)

    # --- JIT-compiled training step ---
    @jax.jit
    def train_step(params, opt_state, batch_inp, batch_tgt):
        loss, grads = jax.value_and_grad(batch_loss_fn)(params, batch_inp, batch_tgt, box_reg_weight, mask_reg_weight)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, loss

    # --- Training loop ---
    print(f"\nTraining for {n_steps} steps (batch_size={batch_size}, lr={lr})...\n")

    for step in range(n_steps):
        indices = rng.choice(n_data, min(batch_size, n_data), replace=False)
        batch_inp = all_inputs[indices]
        batch_tgt = all_targets[indices]

        params, opt_state, loss = train_step(params, opt_state, batch_inp, batch_tgt)

        if step % log_every == 0:
            n_solved, n_total, pix, ints = validate(params, examples)
            print(
                f"  Step {step:5d} | Loss {float(loss):.6f} | "
                f"Validation: {n_solved}/{n_total} exact | "
                f"Correct/Interesting: {pix}/{ints}"
            )
            if n_solved == n_total:
                print("\n*** All examples solved! ***")
                return params

    # --- Final report ---
    n_solved, n_total, pix, ints = validate(params, examples)
    print(f"\nFinished. Validation: {n_solved}/{n_total} exact")
    print(f"Correct/Interesting: {pix}/{ints}")

    return params


# ============================================================
# 9. Example usage
# ============================================================

if __name__ == "__main__":
    '''
    input_grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
    input_grid[:20, :20] = 1
    input_grid[4:8, 4:8] = 3
    input_grid[15:20, 15:20] = 7

    target_grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
    target_grid[:20, :20] = 1
    target_grid[7:11, 9:13] = 3
    target_grid[15:20, 15:20] = 7
    '''
    task_name = '05f2a901'
    task_pixels = load_task_data_as_pixels(task_name)

    example = 0
    input_grid = task_pixels['train'][example]['input']
    target_grid = task_pixels['train'][example]['output']
    examples = [(input_grid, target_grid)]

    params = train(
        examples,
        use_rotations=False,
        n_color_perms=200,
        batch_size=64,
        n_steps=5000,
        lr=5e-2,
        seed=42,
        log_every=100,
        box_reg_weight=0.1,
        mask_reg_weight=1
    )

    # --- Inspect ---
    x_oh = one_hot_encode(examples[0][0])
    mask_probs, vector = forward(params, x_oh)
    binary_mask, int_vector = discretise_outputs(mask_probs, vector)

    print(f"\nLearned vector: {int_vector}  (expected: [3, 5])")
    print(f"Mask sum:       {binary_mask.sum()}  (expected: 16)")
    print(f"Mask covers color-3 block: {binary_mask[4:8, 4:8].sum()}/16")
    print(f"Mask covers distractor:    {binary_mask[15:20, 15:20].sum()}/25")