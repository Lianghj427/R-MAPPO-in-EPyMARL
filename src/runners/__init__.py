REGISTRY = {}

from .rmappo_parallel_runner import ParallelRunner as RMAPPOParallelRunner
REGISTRY['rmappo_parallel'] = RMAPPOParallelRunner

from .test_episode_runner import EpisodeRunner
REGISTRY["test_episode"] = EpisodeRunner
