# GigaLearnCPP thread pool batching

`gigalearn_threadpool_batch.patch` applies to
`cpp/third_party/GigaLearnCPP-Leak/GigaLearnCPP/RLGymCPP/src/RLGymCPP/ThreadPool.h`
(third_party is gitignored, so the patch is stored here).

Problem: `ThreadPool::StartBatchedJobs` submitted one task per arena. With 2048
solo arenas, submitting the first half and the second half each cost about 6 ms
per env step, roughly 0.85-0.9 s per iteration each. Profiling showed obs
standardization is not the cause: `standardize_obs` is only read from a
`ppo`/`cpp` config section, and `config_freestyle.yaml` puts it under
`training:`, so it is off and checkpoints contain no obs stats.

Fix: submit one task per worker thread, each handling a contiguous range of
arenas. Each arena still does exactly the same work.

Apply:
    cd cpp/third_party/GigaLearnCPP-Leak
    patch -p1 < ../../../patches/gigalearn_threadpool_batch.patch
    cd ../../build-freestyle && ninja WallFreestyleTrainer

# GigaLearnCPP asynchronous collection and throughput patch

`gigalearn_async_throughput.patch` is independent of the thread-pool patch and
should be applied in addition to it:

    cd cpp/third_party/GigaLearnCPP-Leak
    patch -p1 < ../../../patches/gigalearn_async_throughput.patch
    cd ../../.. 
    cd cpp/build-freestyle && ninja WallFreestyleTrainer

It adds optional overlap between collection and PPO. Collection uses a separate
snapshot of the policy, and PPO uses the behavior policy's stored log-probabilities.
It also removes temporary per-player observation allocations, optionally stages
inference inputs in pinned memory, defers PPO metric readbacks, and retains the
CUDA cache between iterations.

WallFreestyleTrainer defaults (environment variables override them):

- `GGL_ASYNC_COLLECTION=0`: synchronous collection. In the 24M-step benchmark,
  asynchronous collection was faster but reduced air touches and chain length,
  so it remains opt-in.
- `GGL_ASYNC_REFRESH=1`: with asynchronous collection, refresh the snapshot as
  soon as the previous PPO update finishes during a rollout.
- `GGL_DEFER_PPO_METRICS=1`: copy PPO reporting metrics to the CPU once per iteration.
- `GGL_KEEP_CUDA_CACHE=1`: do not empty the CUDA cache every iteration.
- `GGL_PINNED_MEMORY=0`: optional pinned inference input staging.
