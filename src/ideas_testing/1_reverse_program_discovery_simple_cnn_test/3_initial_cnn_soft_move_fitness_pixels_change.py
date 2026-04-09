
"""
CNN trained with CMA-ES for learning grid transformations.

Architecture:
    Input:  32x32 integer grid (values 0-10, one-hot encoded to 32x32x11)
    Conv:   3x3 kernel, 2 filters, same padding, ReLU
    Heads:  - 1x1 conv -> sigmoid -> 32x32 mask
            - global avg pool -> linear -> tanh*32 -> 2D translation vector
    f:      translate masked pixels by integer vector
    Output: 32x32 integer grid

Training:
    CMA-ES (with bipop restarts) minimising soft MSE loss.
    Data augmentation via color permutations and optional rotations.
    Validation via hard exact-match pixel count.
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
import cma


# ============================================================
# Constants
# ============================================================

NUM_COLORS = 11
GRID_SIZE = 32
TOTAL_PIXELS = GRID_SIZE * GRID_SIZE
NUM_FILTERS = 2

# Parameter shapes and total count
PARAM_SHAPES = {
    "conv_w": (3, 3, NUM_COLORS, NUM_FILTERS),  # 198
    "conv_b": (NUM_FILTERS,),                     # 2
    "mask_w": (1, 1, NUM_FILTERS, 1),            # 2
    "mask_b": (1,),                               # 1
    "vec_w": (NUM_FILTERS, 2),                    # 4
    "vec_b": (2,),                                # 2
}
N_PARAMS = sum(int(np.prod(s)) for s in PARAM_SHAPES.values())  # 209


# ============================================================
# 1. CNN Model (JAX)
# ============================================================

def flat_to_params(flat):
    """Reshape a flat parameter vector into a dict of arrays."""
    params = {}
    idx = 0
    for name, shape in PARAM_SHAPES.items():
        size = int(np.prod(shape))
        params[name] = jnp.reshape(flat[idx : idx + size], shape)
        idx += size
    return params


@jax.jit
def forward(flat_params, x_onehot):
    """
    CNN forward pass.

    Args:
        flat_params: (N_PARAMS,) flat parameter vector
        x_onehot:    (32, 32, 11) one-hot encoded input grid

    Returns:
        mask_probs: (32, 32) continuous values in [0, 1]
        vector:     (2,)     real-valued translation vector in [-32, 32]
    """
    p = flat_to_params(flat_params)
    x = x_onehot[None, ...]  # (1, 32, 32, 11)

    # --- Conv layer: 3x3, 2 filters, same padding, ReLU ---
    h = lax.conv_general_dilated(
        x, p["conv_w"],
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    h = jax.nn.relu(h + p["conv_b"])  # (1, 32, 32, 2)

    # --- Mask head: 1x1 conv -> sigmoid ---
    mask_logits = lax.conv_general_dilated(
        h, p["mask_w"],
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    mask_probs = jax.nn.sigmoid(mask_logits[0, :, :, 0] + p["mask_b"][0])

    # --- Vector head: global average pool -> linear -> tanh * 32 ---
    pooled = jnp.mean(h[0], axis=(0, 1))  # (2,)
    vector = jnp.tanh(pooled @ p["vec_w"] + p["vec_b"]) * 32.0

    return mask_probs, vector


def one_hot_encode(grid):
    """Encode (32, 32) integer grid to (32, 32, 11) one-hot."""
    return jnp.eye(NUM_COLORS)[grid]


def discretise_outputs(mask_probs, vector):
    """Convert soft CNN outputs to hard mask and integer vector."""
    binary_mask = (np.asarray(mask_probs) > 0.5).astype(np.int32)
    int_vector = np.clip(np.round(np.asarray(vector)), -32, 32).astype(np.int32)
    return binary_mask, int_vector


# ============================================================
# 2. Hard f: translate masked pixels by integer vector
# ============================================================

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

    # Source positions of masked pixels
    src_y, src_x = np.where(binary_mask)

    # Save original values before blacking out
    original_values = input_grid[src_y, src_x]

    # Black out masked pixels at their original positions (1 = black)
    output[src_y, src_x] = 1

    # Paste at translated positions
    dst_y = src_y + dy
    dst_x = src_x + dx

    valid = (
        (dst_y >= 0) & (dst_y < GRID_SIZE) &
        (dst_x >= 0) & (dst_x < GRID_SIZE)
    )

    output[dst_y[valid], dst_x[valid]] = original_values[valid]
    return output


# ============================================================
# 3. Soft f: differentiable translation with bilinear interp
# ============================================================

@jax.jit
def soft_f(input_onehot, mask_probs, vector):
    """
    Soft (differentiable) version of hard_f using bilinear interpolation.

    Args:
        input_onehot: (32, 32, 11) one-hot encoded input
        mask_probs:   (32, 32)     mask probabilities in [0, 1]
        vector:       (2,)         real-valued translation [dy, dx]

    Returns:
        (32, 32, 11) soft output grid (continuous probabilities per color)
    """
    # One-hot for black (color 1)
    black = jnp.zeros(NUM_COLORS).at[1].set(1.0)

    # Soft masked input: blend original toward black based on mask probability
    mask_3d = mask_probs[:, :, None]
    blacked_out = input_onehot * (1.0 - mask_3d) + black[None, None, :] * mask_3d

    # Extract just the masked content (what gets translated)
    masked_content = input_onehot * mask_3d

    # Bilinear interpolation for soft translation
    dy, dx = vector[0], vector[1]
    gy, gx = jnp.meshgrid(
        jnp.arange(GRID_SIZE, dtype=jnp.float32),
        jnp.arange(GRID_SIZE, dtype=jnp.float32),
        indexing="ij",
    )
    src_y = gy - dy
    src_x = gx - dx

    # Clamp to grid bounds
    src_y = jnp.clip(src_y, 0.0, GRID_SIZE - 1.001)
    src_x = jnp.clip(src_x, 0.0, GRID_SIZE - 1.001)

    y0 = jnp.floor(src_y).astype(jnp.int32)
    x0 = jnp.floor(src_x).astype(jnp.int32)
    y1 = jnp.minimum(y0 + 1, GRID_SIZE - 1)
    x1 = jnp.minimum(x0 + 1, GRID_SIZE - 1)

    wy = src_y - y0.astype(np.float32)
    wx = src_x - x0.astype(np.float32)

    # Bilinear blend of masked content
    translated = (
        masked_content[y0, x0] * ((1 - wy) * (1 - wx))[:, :, None]
        + masked_content[y1, x0] * (wy * (1 - wx))[:, :, None]
        + masked_content[y0, x1] * ((1 - wy) * wx)[:, :, None]
        + masked_content[y1, x1] * (wy * wx)[:, :, None]
    )

    # Combine: blacked-out base + translated content on top
    # translated_strength indicates how much translated content to overlay
    translated_strength = jnp.sum(translated, axis=-1, keepdims=True)
    output = blacked_out * (1.0 - translated_strength) + translated

    return output


# ============================================================
# 4. Data augmentation
# ============================================================

def augment_color_permutations(input_grid, target_grid, rng, n_perms):
    """Generate augmented pairs by permuting colors 2-10, keeping 0 and 1 fixed."""
    pairs = [(input_grid.copy(), target_grid.copy())]
    for _ in range(n_perms):
        # Identity mapping for 0 and 1, permute 2-10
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
    """
    Expand original examples via color permutations and optional rotations.

    Args:
        examples:       list of (input_grid, target_grid) pairs
        rng:            numpy random Generator
        n_color_perms:  color permutations per base pair
        use_rotations:  also apply 8-fold rotation/reflection augmentation

    Returns:
        List of (input_grid, target_grid) pairs
    """
    augmented = []
    for inp, tgt in examples:
        base_pairs = augment_rotations(inp, tgt) if use_rotations else [(inp, tgt)]
        for bi, bt in base_pairs:
            augmented.extend(augment_color_permutations(bi, bt, rng, n_color_perms))
    return augmented


# ============================================================
# 5. Fitness and validation
# ============================================================

@jax.jit
def soft_fitness_single_all_pixels(flat_params, input_grid, target_grid):
    """
    Compute soft MSE loss for one example (lower is better).

    Uses one-hot encoding and soft_f for a fully continuous pipeline.
    """
    input_oh = one_hot_encode(input_grid)
    target_oh = one_hot_encode(target_grid)
    mask_probs, vector = forward(flat_params, input_oh)
    predicted_oh = soft_f(input_oh, mask_probs, vector)
    # Weight errors by how much the pixel differs from input
    # This amplifies signal at the pixels that actually need to change
    input_diff = jnp.sum((input_oh - target_oh) ** 2, axis=-1)
    weights = 1.0 + 10.0 * input_diff  # 1x for matching pixels, 11x for differing
    pixel_errors = jnp.sum((predicted_oh - target_oh) ** 2, axis=-1)
    return jnp.mean(weights * pixel_errors)


@jax.jit
def soft_fitness_single(flat_params, input_grid, target_grid):
    """
    Compute soft MSE loss only on interesting pixels (lower is better).

    Ignores pixels where both predicted and target are background (color 0 or 1).
    Uses soft weighting so the transition is smooth for CMA-ES.
    """
    input_oh = one_hot_encode(input_grid)
    target_oh = one_hot_encode(target_grid)
    mask_probs, vector = forward(flat_params, input_oh)
    predicted_oh = soft_f(input_oh, mask_probs, vector)

    # Soft background indicator: sum of probability on channels 0 and 1
    # Near 1.0 for background pixels, near 0.0 for colored pixels
    target_bg = target_oh[:, :, 0] + target_oh[:, :, 1]
    pred_bg = predicted_oh[:, :, 0] + predicted_oh[:, :, 1]

    # Pixel is ignored only when BOTH are background
    both_bg = target_bg * pred_bg
    weight = 1.0 - both_bg  # ~0 when both bg, ~1 when either has color

    pixel_errors = jnp.sum((predicted_oh - target_oh) ** 2, axis=-1)
    weighted_errors = weight * pixel_errors

    # Normalise by number of interesting pixels to keep scale consistent
    n_interesting = jnp.maximum(jnp.sum(weight), 1.0)
    return jnp.sum(weighted_errors) / n_interesting

def evaluate_single_hard(flat_params, input_grid, target_grid):
    """
    Run the hard pipeline on one example and return correct pixel count.
    """
    x_oh = one_hot_encode(input_grid)
    mask_probs, vector = forward(flat_params, x_oh)
    binary_mask, int_vector = discretise_outputs(mask_probs, vector)
    predicted = hard_f(np.asarray(input_grid), binary_mask, int_vector)
    return int(np.sum(predicted == np.asarray(target_grid)))


def fitness(flat_params, dataset, sample_size=None, rng=None):
    """
    Soft fitness for CMA-ES (to be minimised).

    Uses weighted MSE on one-hot encoded outputs through the soft pipeline.
    """
    if sample_size and sample_size < len(dataset) and rng is not None:
        indices = rng.choice(len(dataset), sample_size, replace=False)
        subset = [dataset[i] for i in indices]
    else:
        subset = dataset

    jax_params = jnp.array(flat_params)
    total_loss = sum(
        float(soft_fitness_single(jax_params, inp, tgt))
        for inp, tgt in subset
    )
    return total_loss / len(subset)


def validate(flat_params, examples):
    """
    Check exact match on original (non-augmented) examples.

    Returns:
        n_solved:     number of perfectly solved examples
        n_total:      total number of examples
        pixel_counts: list of correct pixel counts per example
    """
    pixel_counts = [evaluate_single_hard(flat_params, inp, tgt) for inp, tgt in examples]
    n_solved = sum(1 for c in pixel_counts if c == TOTAL_PIXELS)
    return n_solved, len(examples), pixel_counts


# ============================================================
# 6. CMA-ES training loop with bipop restarts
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
    Train the CNN using CMA-ES with bipop restarts.

    Args:
        examples:          list of (input_grid, target_grid) pairs
        use_rotations:     augment with rotations/reflections
        n_color_perms:     color permutations per base example
        eval_sample_size:  examples sampled per fitness evaluation
        max_generations:   CMA-ES iteration limit per restart
        sigma0:            initial step size
        seed:              random seed
        log_every:         generations between progress logs
        popsize_factor:    multiplier on default population size
        max_restarts:      number of bipop restarts

    Returns:
        best_params:  best flat parameter vector found
        best_fitness: corresponding fitness value
    """
    rng = np.random.default_rng(seed)

    # --- Build augmented dataset ---
    print("Building augmented dataset...")
    dataset = build_augmented_dataset(examples, rng, n_color_perms, use_rotations)
    print(f"  Original examples: {len(examples)}")
    print(f"  Augmented pairs:   {len(dataset)}")
    print(f"  Parameters:        {N_PARAMS}")

    # --- Objective function for CMA-ES ---
    def objective(x):
        return fitness(x, dataset, eval_sample_size, rng)

    # --- Run CMA-ES with bipop restarts ---
    default_popsize = 4 + int(3 * np.log(N_PARAMS))
    popsize = default_popsize * popsize_factor

    print(f"  Population size:   {popsize}")
    print(f"  Initial sigma:     {sigma0}")
    print(f"  Max restarts:      {max_restarts}")
    print(f"\nStarting optimisation...\n")

    best_ever_fitness = float("inf")
    best_ever_params = None

    for restart in range(max_restarts + 1):
        # Alternate between large and small populations (bipop-like)
        if restart == 0:
            current_popsize = popsize
            current_sigma = sigma0
        elif restart % 2 == 1:
            # Large population restart for exploration
            current_popsize = popsize * 2
            current_sigma = sigma0 * 2.0
        else:
            # Small population restart for local refinement
            current_popsize = max(popsize // 2, default_popsize)
            current_sigma = sigma0 * 0.5

        # Start from best known or random
        if best_ever_params is not None and restart % 2 == 0:
            x0 = best_ever_params + rng.normal(0, 0.1, N_PARAMS)
        else:
            x0 = rng.normal(0, 0.3, N_PARAMS)

        x0 = x0.tolist()

        es = cma.CMAEvolutionStrategy(x0, current_sigma, {
            "seed": seed + restart,
            "maxiter": max_generations,
            "popsize": current_popsize,
            "tolfun": 1e-11,
            "tolx": 1e-11,
            "verbose": -1,
        })

        print(f"--- Restart {restart} | popsize={current_popsize} | "
              f"sigma={current_sigma:.2f} ---")

        generation = 0
        while not es.stop():
            candidates = es.ask()
            fitnesses = [objective(c) for c in candidates]
            es.tell(candidates, fitnesses)

            # Track best
            gen_best_idx = int(np.argmin(fitnesses))
            if fitnesses[gen_best_idx] < best_ever_fitness:
                best_ever_fitness = fitnesses[gen_best_idx]
                best_ever_params = np.array(candidates[gen_best_idx])

            # Periodic logging
            if generation % log_every == 0:
                n_solved, n_total, pix = validate(
                    jnp.array(best_ever_params), examples
                )
                print(
                    f"  Gen {generation:5d} | "
                    f"Loss {min(fitnesses):.6f} | "
                    f"Best {best_ever_fitness:.6f} | "
                    f"Validation: {n_solved}/{n_total} exact | "
                    f"Pixels: {pix}"
                )
                if n_solved == n_total:
                    print("\n*** All examples solved! ***")
                    return best_ever_params, best_ever_fitness

            generation += 1

        # End of restart check
        n_solved, n_total, pix = validate(jnp.array(best_ever_params), examples)
        print(f"  Restart {restart} finished | Pixels: {pix}")
        if n_solved == n_total:
            print("\n*** All examples solved! ***")
            return best_ever_params, best_ever_fitness

    # --- Final report ---
    n_solved, n_total, pix = validate(jnp.array(best_ever_params), examples)
    print(f"\nFinished all restarts.")
    print(f"Final validation: {n_solved}/{n_total} exact match")
    print(f"Pixels correct:  {pix}")

    return best_ever_params, best_ever_fitness


# ============================================================
# 7. Example usage
# ============================================================

if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # --- Create a synthetic task ---
    # Input: color-1 background region, a 4x4 block of color 3 at (4,4),
    #        and a distractor block of color 7.
    # Expected: mask the color-3 block, translate by (dy=3, dx=5).
    # hard_f blacks out the source to color 1 (matches background),
    # pastes at translated position. Distractor untouched.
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
        sigma0=0.6,
        seed=42,
        popsize_factor=3,
        max_restarts=9,
    )

    # --- Inspect the learned outputs ---
    x_oh = one_hot_encode(examples[0][0])
    mask_probs, vector = forward(jnp.array(best_params), x_oh)
    binary_mask, int_vector = discretise_outputs(mask_probs, vector)

    print(f"\nLearned vector: {int_vector}  (expected: [3, 5])")
    print(f"Mask sum:       {binary_mask.sum()}  (expected: 16)")
    print(f"Mask covers color-3 block: {binary_mask[4:8, 4:8].sum()}/16")
    print(f"Mask covers distractor:    {binary_mask[15:20, 15:20].sum()}/25")