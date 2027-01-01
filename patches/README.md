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
