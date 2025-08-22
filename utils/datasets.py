import numpy as np

# --- Utility Functions (replacing jax.tree_util) ---

def tree_map(func, *trees):
    """
    Applies a function to all leaves of pytree-like structures (dicts of arrays).
    It assumes all trees have the same structure.
    """
    if not trees:
        return None
    
    first_tree = trees[0]
    if isinstance(first_tree, dict):
        # Assumes all trees are dicts with the same keys
        return {
            k: tree_map(func, *[t[k] for t in trees])
            for k in first_tree.keys()
        }
    else:
        # It's a leaf node
        return func(*trees)

def tree_leaves(tree):
    """Gets all leaves of a pytree-like structure."""
    leaves = []
    if isinstance(tree, dict):
        for v in tree.values():
            leaves.extend(tree_leaves(v))
    else:
        leaves.append(tree)
    return leaves

# --- Core Functions ---

def get_size(data):
    """Return the size of the dataset."""
    sizes = tree_map(lambda arr: len(arr), data)
    return max(tree_leaves(sizes))

def random_crop(img, crop_from, padding):
    """
    Randomly crop an image.

    Args:
        img: Image to crop.
        crop_from: Coordinates to crop from (y, x, c).
        padding: Padding size.
    """
    padded_img = np.pad(img, ((padding, padding), (padding, padding), (0, 0)), mode='edge')
    y_start, x_start, _ = crop_from
    h, w, c = img.shape
    return padded_img[y_start:y_start + h, x_start:x_start + w, :]

def batched_random_crop(imgs, crop_froms, padding):
    """Batched version of random_crop."""
    return np.stack([
        random_crop(img, crop_from, padding)
        for img, crop_from in zip(imgs, crop_froms)
    ])

# --- Classes ---

class Dataset(dict):
    """Dataset class, inheriting from dict for simplicity."""

    @classmethod
    def create(cls, freeze=True, **fields):
        """
        Create a dataset from the fields.

        Args:
            freeze: Whether to make the arrays read-only.
            **fields: Keys and values of the dataset.
        """
        data = fields
        assert 'observations' in data
        if freeze:
            tree_map(lambda arr: arr.setflags(write=False), data)
        return cls(data)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = get_size(self)
        self.frame_stack = None  # Number of frames to stack; set outside the class.
        self.p_aug = None  # Image augmentation probability; set outside the class.
        self.return_next_actions = False  # Whether to additionally return next actions; set outside the class.

        # Compute terminal and initial locations.
        if 'terminals' in self and self.size > 0:
            self.terminal_locs = np.nonzero(self['terminals'] > 0)[0]
            self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1])
        else:
            self.terminal_locs = np.array([], dtype=np.int64)
            self.initial_locs = np.array([0], dtype=np.int64)

    def get_random_idxs(self, num_idxs):
        """Return `num_idxs` random indices."""
        return np.random.randint(self.size, size=num_idxs)

    def sample(self, batch_size: int, idxs=None):
        """Sample a batch of transitions."""
        if idxs is None:
            idxs = self.get_random_idxs(batch_size)
        batch = self.get_subset(idxs)

        if self.frame_stack is not None:
            # Stack frames.
            initial_state_idxs = self.initial_locs[np.searchsorted(self.initial_locs, idxs, side='right') - 1]
            obs = []  # Will be [ob[t - frame_stack + 1], ..., ob[t]].
            next_obs = []  # Will be [ob[t - frame_stack + 2], ..., ob[t], next_ob[t]].
            for i in reversed(range(self.frame_stack)):
                # Use the initial state if the index is out of bounds.
                cur_idxs = np.maximum(idxs - i, initial_state_idxs)
                obs.append(tree_map(lambda arr: arr[cur_idxs], self['observations']))
                if i != self.frame_stack - 1:
                    next_obs.append(tree_map(lambda arr: arr[cur_idxs], self['observations']))
            next_obs.append(tree_map(lambda arr: arr[idxs], self['next_observations']))

            batch['observations'] = tree_map(lambda *args: np.concatenate(args, axis=-1), *obs)
            batch['next_observations'] = tree_map(lambda *args: np.concatenate(args, axis=-1), *next_obs)
        
        if self.p_aug is not None and np.random.rand() < self.p_aug:
            # Apply random-crop image augmentation.
            self.augment(batch, ['observations', 'next_observations'])
            
        return batch

    def sample_sequence(self, batch_size, sequence_length, discount):
        """Sample a batch of sequences."""
        idxs = np.random.randint(self.size - sequence_length + 1, size=batch_size)
        
        data = {k: v[idxs] for k, v in self.items()}

        rewards = np.zeros(data['rewards'].shape + (sequence_length,), dtype=float)
        masks = np.ones(data['masks'].shape + (sequence_length,), dtype=float)
        valid = np.ones(data['masks'].shape + (sequence_length,), dtype=float)
        observations = np.zeros(data['observations'].shape[:-1] + (sequence_length, data['observations'].shape[-1]), dtype=float)
        next_observations = np.zeros(data['observations'].shape[:-1] + (sequence_length, data['observations'].shape[-1]), dtype=float)
        actions = np.zeros(data['actions'].shape[:-1] + (sequence_length, data['actions'].shape[-1]), dtype=float)
        terminals = np.zeros(data['terminals'].shape + (sequence_length,), dtype=float)
        next_actions = np.zeros(data['actions'].shape[:-1] + (sequence_length, data['actions'].shape[-1]), dtype=float)
        
        # Fill in each of the chunk_length dimensions
        for i in range(sequence_length):
            cur_idxs = idxs + i

            if i == 0:
                rewards[..., 0] = self['rewards'][cur_idxs]
                masks[..., 0] = self["masks"][cur_idxs]
                terminals[..., 0] = self["terminals"][cur_idxs]
            else:
                rewards[..., i] = rewards[..., i - 1] + self['rewards'][cur_idxs] * (discount ** i)
                masks[..., i] = np.minimum(masks[..., i-1], self["masks"][cur_idxs])
                terminals[..., i] = np.maximum(terminals[..., i-1], self["terminals"][cur_idxs])
                valid[..., i] = (1.0 - terminals[..., i - 1])
            
            actions[..., i, :] = self['actions'][cur_idxs]
            next_observations[..., i, :] = self['next_observations'][cur_idxs]
            observations[..., i, :] = self['observations'][cur_idxs]
            next_actions[..., i, :] = self['actions'][np.minimum(cur_idxs + 1, self.size - 1)]
            
        return dict(
            observations=data['observations'].copy(),
            full_observations=observations,
            actions=actions,
            masks=masks,
            rewards=rewards,
            terminals=terminals,
            valid=valid,
            next_observations=next_observations,
            next_actions=next_actions,
        )

    def get_subset(self, idxs):
        """Return a subset of the dataset given the indices."""
        result = tree_map(lambda arr: arr[idxs], self)
        if self.return_next_actions:
            # WARNING: This is incorrect at the end of the trajectory. Use with caution.
            result['next_actions'] = self['actions'][np.minimum(idxs + 1, self.size - 1)]
        return result

    def augment(self, batch, keys):
        """Apply image augmentation to the given keys."""
        padding = 3
        
        first_key = keys[0]
        # Handle both nested and flat observation structures
        if isinstance(batch[first_key], dict):
            # Assumes all images in the dict have same batch size
            some_image_key = list(batch[first_key].keys())[0]
            batch_size = len(batch[first_key][some_image_key])
        else:
            batch_size = len(batch[first_key])
            
        crop_froms = np.random.randint(0, 2 * padding + 1, (batch_size, 2))
        crop_froms = np.concatenate([crop_froms, np.zeros((batch_size, 1), dtype=np.int64)], axis=1)

        for key in keys:
            batch[key] = tree_map(
                lambda arr: batched_random_crop(arr, crop_froms, padding) if len(arr.shape) == 4 else arr,
                batch[key],
            )

class ReplayBuffer(Dataset):
    """
    Replay buffer class. This class extends Dataset to support adding transitions.
    """

    @classmethod
    def create(cls, transition, size):
        """
        Create a replay buffer from an example transition.

        Args:
            transition: Example transition (dict).
            size: Size of the replay buffer.
        """
        def create_buffer(example):
            example = np.array(example)
            return np.zeros((size, *example.shape), dtype=example.dtype)

        buffer_dict = tree_map(create_buffer, transition)
        return cls(buffer_dict)

    @classmethod
    def create_from_initial_dataset(cls, init_dataset, size):
        """
        Create a replay buffer from an initial dataset.

        Args:
            init_dataset: Initial dataset.
            size: Size of the replay buffer.
        """
        def create_buffer(init_buffer):
            buffer = np.zeros((size, *init_buffer.shape[1:]), dtype=init_buffer.dtype)
            buffer[: len(init_buffer)] = init_buffer
            return buffer

        buffer_dict = tree_map(create_buffer, init_dataset)
        dataset = cls(buffer_dict)
        dataset.size = dataset.pointer = get_size(init_dataset)
        return dataset

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_size = get_size(self)
        self.size = 0
        self.pointer = 0

    def add_transition(self, transition):
        """Add a transition to the replay buffer."""
        def set_idx(buffer, new_element):
            buffer[self.pointer] = new_element

        tree_map(set_idx, self, transition)
        self.pointer = (self.pointer + 1) % self.max_size
        self.size = min(self.max_size, self.size + 1)

    def clear(self):
        """Clear the replay buffer."""
        self.size = self.pointer = 0


def add_history(dataset, history_length):
    """Adds observation and action history to the dataset."""
    size = dataset.size
    (terminal_locs,) = np.nonzero(dataset['terminals'] > 0)
    initial_locs = np.concatenate([[0], terminal_locs[:-1] + 1])
    assert terminal_locs[-1] == size - 1, "The last transition must be terminal for history calculation."

    idxs = np.arange(size)
    initial_state_idxs = initial_locs[np.searchsorted(initial_locs, idxs, side='right') - 1]
    obs_rets = []
    acts_rets = []
    
    for i in reversed(range(1, history_length)):
        cur_idxs = np.maximum(idxs - i, initial_state_idxs)
        outside = (idxs - i < initial_state_idxs)[..., None]

        # Define a masking function that adapts to the tensor's rank
        def apply_mask(arr):
            data_slice = arr[cur_idxs]
            mask = outside
            # Reshape mask to be broadcastable with the data_slice
            while mask.ndim < data_slice.ndim:
                mask = np.expand_dims(mask, -1)
            return data_slice * (~mask)

        obs_rets.append(tree_map(apply_mask, dataset['observations']))
        acts_rets.append(tree_map(apply_mask, dataset['actions']))
    
    # CORRECTED: Stack along axis=1 to create the new history dimension
    observation_history = tree_map(lambda *args: np.stack(args, axis=1), *obs_rets)
    action_history = tree_map(lambda *args: np.stack(args, axis=1), *acts_rets)
    
    new_data = dict(dataset) # Create a mutable copy
    new_data['observation_history'] = observation_history
    new_data['action_history'] = action_history

    return Dataset(**new_data)


if __name__ == '__main__':
    # --- Test Configuration ---
    DATASET_SIZE = 100
    BATCH_SIZE = 16
    REPLAY_BUFFER_SIZE = 1000
    IMG_SHAPE = (32, 32, 3)
    ACTION_DIM = 6
    SEQUENCE_LENGTH = 10
    HISTORY_LENGTH = 4
    DISCOUNT = 0.99

    # --- 1. Create a dummy dataset ---
    print("1. Creating a dummy dataset...")
    dummy_data = {
        'observations': np.random.rand(DATASET_SIZE, *IMG_SHAPE).astype(np.float32),
        'actions': np.random.rand(DATASET_SIZE, ACTION_DIM).astype(np.float32),
        'rewards': np.random.rand(DATASET_SIZE).astype(np.float32),
        'terminals': np.zeros(DATASET_SIZE, dtype=np.bool_),
        'masks': np.ones(DATASET_SIZE, dtype=np.bool_),
        'next_observations': np.random.rand(DATASET_SIZE, *IMG_SHAPE).astype(np.float32),
    }
    # Make some trajectories for realistic testing. The last must be terminal.
    dummy_data['terminals'][[19, 49, 99]] = True
    ds = Dataset.create(**dummy_data)
    print(f"Dataset created with size: {ds.size}")
    assert ds.size == DATASET_SIZE
    assert not ds['observations'].flags.writeable # Check if frozen
    print("✅ Dataset creation test passed.\n")

    # --- 2. Test sampling ---
    print("2. Testing single transition sampling...")
    batch = ds.sample(BATCH_SIZE)
    assert batch['observations'].shape == (BATCH_SIZE, *IMG_SHAPE)
    assert batch['actions'].shape == (BATCH_SIZE, ACTION_DIM)
    print("✅ Sampling test passed.\n")

    # --- 3. Test frame stacking ---
    print("3. Testing frame stacking during sampling...")
    ds.frame_stack = 3
    batch_stacked = ds.sample(BATCH_SIZE)
    expected_channels = IMG_SHAPE[-1] * ds.frame_stack
    assert batch_stacked['observations'].shape == (BATCH_SIZE, IMG_SHAPE[0], IMG_SHAPE[1], expected_channels)
    assert batch_stacked['next_observations'].shape == (BATCH_SIZE, IMG_SHAPE[0], IMG_SHAPE[1], expected_channels)
    ds.frame_stack = None # Reset
    print("✅ Frame stacking test passed.\n")

    # --- 4. Test image augmentation ---
    print("4. Testing image augmentation...")
    ds.p_aug = 1.0 # Always augment
    batch_aug = ds.sample(BATCH_SIZE)
    # Augmentation doesn't change shape, just content. We just check if it runs.
    assert batch_aug['observations'].shape == (BATCH_SIZE, *IMG_SHAPE)
    print("✅ Augmentation test passed.\n")
    ds.p_aug = None # Reset

    # --- 5. Test sequence sampling ---
    print("5. Testing sequence sampling...")
    seq = ds.sample_sequence(BATCH_SIZE, SEQUENCE_LENGTH, DISCOUNT)
    assert seq['actions'].shape == (BATCH_SIZE, SEQUENCE_LENGTH, ACTION_DIM)
    assert seq['full_observations'].shape == (BATCH_SIZE, IMG_SHAPE[0], IMG_SHAPE[1], SEQUENCE_LENGTH, IMG_SHAPE[2])
    print("✅ Sequence sampling test passed.\n")

    # --- 6. Test ReplayBuffer ---
    print("6. Testing ReplayBuffer...")
    example_transition = tree_map(lambda arr: arr[0], dummy_data)
    rb = ReplayBuffer.create(example_transition, REPLAY_BUFFER_SIZE)
    assert rb.size == 0 and rb.pointer == 0
    rb.add_transition(example_transition)
    assert rb.size == 1 and rb.pointer == 1
    # Fill buffer
    for _ in range(REPLAY_BUFFER_SIZE):
        rb.add_transition(example_transition)
    assert rb.size == REPLAY_BUFFER_SIZE
    assert rb.pointer == 1 # Wraps around
    print("✅ ReplayBuffer test passed.\n")
    
    # --- 7. Test history augmentation ---
    print("7. Testing add_history function...")
    ds_with_hist = add_history(ds, history_length=HISTORY_LENGTH)
    assert 'observation_history' in ds_with_hist
    assert 'action_history' in ds_with_hist
    
    # History length is H-1 because it doesn't include the current step
    expected_hist_len = HISTORY_LENGTH - 1
    
    # Expected shape: (Batch, History, ...)
    assert ds_with_hist['observation_history'].shape == (DATASET_SIZE, expected_hist_len, *IMG_SHAPE)
    assert ds_with_hist['action_history'].shape == (DATASET_SIZE, expected_hist_len, ACTION_DIM)
    print("✅ add_history test passed.\n")

    print("🎉 All tests completed successfully! 🎉")