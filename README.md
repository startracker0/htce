# HTCE: Homeomorphism-Inspired Visual-Topological Memory Canonicalization for Cross-Scene Object-Goal Navigation

HTCE builds a semantic region graph from egocentric color and depth observations. It separates local sightings from objects seen through openings, normalizes passage descriptions, and uses previously successful routes to guide a vision-language navigation policy.

This core release includes the navigation agent, Habitat interface, memory implementation, and launchers for sequential and frozen operation.

## Offline quick start

From the repository root, run the deterministic route-key checks with Python 3.10 or newer. These tests use the standard library and require no simulator, data, or API access.

```bash
python tests/test_homeo_exact_key.py -v
```

## Code map

| Path | Responsibility |
| --- | --- |
| `src/topo_memory/scene_topo_memory.py` | Region association, observation provenance, graph storage, route canonicalization and retrieval |
| `src/topo_memory/prompt_builder.py` | Navigation cues and action guidance |
| `src/SceneTopoMemoryNav_agent.py` | Memory updates, visual parsing and agent integration |
| `src/SceneTopoMemoryCleanRecovery3SPLTune_env.py` | Episode scheduling and agent setup |
| `src/simWrapper.py` | Habitat-Sim sensors and action execution |
| `src/api.py` | Qwen client using a DashScope-compatible endpoint |
| `config/` | Dataset-specific agent, simulator and environment settings |

## Navigation setup

Use a Python environment with Habitat-Sim and its matching Magnum bindings. Install the remaining packages and create a local configuration file.

```bash
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `DASHSCOPE_API_KEY` in `.env`. Optionally set `DASHSCOPE_BASE_URL` for your account's endpoint. Navigation sends images and prompts to the configured model service and may incur charges. Keep credentials private.

Set `DATASET_ROOT` to the directory containing the following folders for your chosen dataset. Obtain scene assets and ObjectNav episodes separately under their respective terms.

| Dataset flag | Scenes | Validation episodes |
| --- | --- | --- |
| `hm3d_v0.1` | `hm3d_v0.1/` | `objectnav_hm3d_v1/val/content/` |
| `hm3d_v0.2` | `hm3d_v0.2/` | `objectnav_hm3d_v2/val/content/` |
| `mp3d` | `mp3d/` | `mp3d_v0.1/val/content/` |

Each HM3D scene directory needs `hm3d_annotated_basis.scene_dataset_config.json`. MP3D uses `mp3d_annotated_basis.scene_dataset_config.json`. Keep the dataset's original scene hierarchy and compressed episode files.

## Sequential navigation

Start with one episode using the depth sensor and Qwen configuration.

```bash
python scripts/main.py --dataset hm3d_v0.2 --instances 1 --instance 0 --num_episodes 1 --name demo
```

Use `python scripts/main.py --help` for overrides. Logs go under `LOG_DIR`. Persistent memory uses `agent_cfg.topo_memory_dir` in the selected YAML. Changing the run name alone reuses that directory. Use a fresh directory to start with empty memory. Use separate writable directories for concurrent workers.

## Frozen memory

First build a source bank on HM3D v0.1. Adjust the episode count to your source split. The command below uses a single worker.

```bash
python scripts/main.py --dataset hm3d_v0.1 --instances 1 --instance 0 --num_episodes 10 --name source
python scripts/prepare_frozen.py ./outputs/topo_memory_homo_hm3dv1_homeo_prompt_wo_guard_v1/hm3dv1_all_scenes.json ./outputs/topo_memory_frozen_hm3dv1_source
python scripts/frozen.py --instances 1 --instance 0 --max_episodes 1
```

The preparation script reads the native memory JSON with populated `rooms` and a `room_edges` mapping. It clears nested `position` and `rotation` fields in a copy and refuses to overwrite an existing snapshot. Set `HTCE_FROZEN_SOURCE_DIR` to the output directory if you change the example path. The launcher expects `hm3dv1_frozen_source.json` there.

Frozen navigation needs both HM3D validation episode directories to select v0.2 scenes absent from v0.1. It reloads the snapshot for each episode and disables persistent learning. Omit `--max_episodes` to process the selected worker's full shard.

## Citation and usage

Please cite the HTCE manuscript by Xiaoran Xu, Yupeng Wu, Tianyu Xue, Xuanran Dong, Yifan Xu, Xiaoshan Yang, and Changsheng Xu.

This repository is released for academic research purposes. Third-party software, datasets and model services remain subject to their own terms.
