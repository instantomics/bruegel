import torch
import torch.nn.functional as F
import numpy as np

class BatchedKMeans:
    """
    A PyTorch implementation of K-Means that clusters multiple datasets in parallel,
    with support for multiple initializations (n_init) and K-Means++.

    The best result for each dataset is chosen based on the lowest inertia.

    Args:
        n_clusters (int): The number of clusters to form.
        n_init (int): Number of times the k-means algorithm will be run with different
                      centroid seeds. The final results will be the best output of
                      n_init consecutive runs in terms of inertia.
        init (str): Method for initialization, {'k-means++', 'random'}.
        max_iter (int): Maximum number of iterations of the k-means algorithm.
        tol (float): Relative tolerance to declare convergence.
        device (str or torch.device): The device to run computations on.
        default_seed (int, optional): A seed for the global PyTorch random number
                                     generator. Used only if per-sample `seeds`
                                     are not provided to the `fit` method.
                                     This ensures reproducibility for the entire batch.
    """
    def __init__(self, n_clusters, n_init=10, init='k-means++', max_iter=300, tol=1e-4, device='cpu', default_seed=None):
        self.n_clusters = n_clusters
        self.n_init = n_init
        
        if init not in ['k-means++', 'random']:
            raise ValueError("The 'init' parameter must be 'k-means++' or 'random'.")
        self.init = init
        
        self.max_iter = max_iter
        self.tol = tol
        self.device = torch.device(device)

        # Final results
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None

        self.default_seed = default_seed

    def _initialize_centroids(self, X, generators=None):
        """Dispatcher for initialization methods."""
        if self.init == 'k-means++':
            return self._initialize_centroids_plusplus(X, generators)
        elif self.init == 'random':
            return self._initialize_centroids_random(X, generators)
        
    def _initialize_centroids_random(self, X, generators=None):
        """Initializes centroids by randomly picking points from the dataset."""
        B, N, D = X.shape
        K = self.n_clusters

        if generators is not None:
            # Use a separate generator for each run in the batch
            # Note: The list comprehension is not parallel, but initialization is usually fast.
            rand_indices = torch.stack([
                torch.randperm(N, device=self.device, generator=g)[:K] for g in generators
            ])
        else:
            # Fallback to the old method using a global seed
            if self.default_seed is not None:
                torch.manual_seed(self.default_seed)
            rand_indices = torch.stack([torch.randperm(N, device=self.device)[:K] for _ in range(B)])

        rand_indices = rand_indices.unsqueeze(-1).expand(-1, -1, D)
        return torch.gather(X, 1, rand_indices)

    def _initialize_centroids_plusplus(self, X, generators=None):
        """
        Initializes centroids using the k-means++ method.
        This is done in a batched manner, but sampling steps require care for per-sample seeding.
        """
        B, N, D = X.shape
        K = self.n_clusters
        centroids = torch.empty(B, K, D, dtype=X.dtype, device=self.device)
        
        batch_indices = torch.arange(B, device=self.device)

        if generators is not None:
            # Use per-run generators for reproducibility
            # Sample first centroids
            first_indices = torch.tensor([
                torch.randint(0, N, (1,), generator=g, device=self.device).item() for g in generators
            ], device=self.device)
        else:
            # Fallback to the old method using a global seed
            if self.default_seed is not None:
                torch.manual_seed(self.default_seed)
            first_indices = torch.randint(0, N, (B,), device=self.device)
            
        centroids[:, 0] = X[batch_indices, first_indices]
        
        min_dist_sq = torch.full((B, N), float('inf'), dtype=X.dtype, device=self.device)

        for k in range(1, K):
            dist_sq_to_last = torch.sum((X - centroids[:, k-1:k, :])**2, dim=2)
            min_dist_sq = torch.minimum(min_dist_sq, dist_sq_to_last)
            
            if generators is not None:
                # Per-run sampling for the next centroids. This requires a loop.
                # While less vectorized, it's necessary for separate seeds.
                next_indices_list = [
                    torch.multinomial(min_dist_sq[i], num_samples=1, generator=generators[i])
                    for i in range(B)
                ]
                next_indices = torch.cat(next_indices_list, dim=0)
            else:
                # Original batched multinomial sampling
                next_indices = torch.multinomial(min_dist_sq, num_samples=1).squeeze(1)

            centroids[:, k] = X[batch_indices, next_indices]
            
        return centroids

    def _calculate_inertia(self, X, labels, centroids):
        B, N, D = X.shape
        labels_expanded = labels.unsqueeze(-1).expand(-1, -1, D)
        point_centers = torch.gather(centroids, 1, labels_expanded)
        dist_sq = torch.sum((X - point_centers)**2, dim=2)
        inertia = torch.sum(dist_sq, dim=1)
        return inertia

    def _kmeans_single_run(self, X, generators=None):
        """Performs a single, batched k-means run."""
        centroids = self._initialize_centroids(X, generators)
        
        for i in range(self.max_iter):
            dist_sq = torch.sum((X.unsqueeze(2) - centroids.unsqueeze(1))**2, dim=3)
            labels = torch.argmin(dist_sq, dim=2)
            
            B, N, D = X.shape
            K = self.n_clusters
            assignments_one_hot = F.one_hot(labels, num_classes=K).to(X.dtype)
            centroids_sum = torch.bmm(assignments_one_hot.transpose(1, 2), X)
            counts = assignments_one_hot.sum(dim=1).unsqueeze(2).add_(1e-9)
            new_centroids = centroids_sum / counts
            
            centroid_shift = torch.norm(new_centroids - centroids, dim=(1, 2))
            if torch.all(centroid_shift <= self.tol):
                break
                
            centroids = new_centroids
        
        dist_sq = torch.sum((X.unsqueeze(2) - centroids.unsqueeze(1))**2, dim=3)
        labels = torch.argmin(dist_sq, dim=2)
        
        return labels, centroids

    def fit(self, X, seeds=None):
        """
        Computes k-means clustering with multiple initializations.

        Args:
            X (torch.Tensor or np.ndarray): Input data of shape (B, N, D), where
                                            B is the batch size, N is the number of
                                            points, and D is the feature dimension.
            seeds (np.ndarray or list, optional): A 1D array or list of integers
                                                  of length B (the batch size).
                                                  Each seed is used for the corresponding
                                                  sample in the batch, enabling
                                                  reproducible initializations per sample.
                                                  If provided, `n_init` runs for sample `i`
                                                  will use seeds `seeds[i]`, `seeds[i]+1`,
                                                  ..., `seeds[i]+n_init-1`. If None,
                                                  `default_seed` (if set) will be used.
        """
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32, device=self.device)
        else:
            X = X.to(self.device)
        
        original_B = X.shape[0]
        
        # --- 1. Expand data for n_init runs ---
        X_expanded = X.repeat_interleave(self.n_init, dim=0)
        
        # --- 2. Prepare generators for reproducible initializations ---
        generators = None
        if seeds is not None:
            if len(seeds) != original_B:
                raise ValueError(f"The length of seeds ({len(seeds)}) must match the batch size of X ({original_B}).")
            
            # Create a generator for each of the B * n_init runs
            # For each original sample seed, create n_init derived seeds
            expanded_seeds = [int(s + i) for s in seeds for i in range(self.n_init)]
            generators = [torch.Generator(device=self.device).manual_seed(s) for s in expanded_seeds]

        # --- 3. Perform all k-means runs in parallel ---
        all_labels, all_centroids = self._kmeans_single_run(X_expanded, generators)
        
        # --- 4. Calculate inertia for all runs ---
        all_inertia = self._calculate_inertia(X_expanded, all_labels, all_centroids)
        
        # --- 5. Select the best run for each original dataset ---
        all_inertia = all_inertia.view(original_B, self.n_init)
        best_run_indices = torch.argmin(all_inertia, dim=1)
        self.inertia_ = all_inertia.min(dim=1).values
        
        # --- 6. Gather the results from the best runs ---
        selection_indices = torch.arange(original_B, device=self.device) * self.n_init + best_run_indices
        self.labels_ = all_labels[selection_indices]
        self.cluster_centers_ = all_centroids[selection_indices]
        
        return self