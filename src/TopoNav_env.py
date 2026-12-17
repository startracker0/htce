from simWrapper import PolarAction
from WMNavText_env import WMNavTextEnv


class TopoNavEnv(WMNavTextEnv):
    """Base ObjectNav environment for topological agents."""

    def _initialize_agent(self, cfg: dict):
        PolarAction.default = PolarAction(cfg["agent_cfg"]["default_action"], 0, "default")
        cfg["agent_cfg"]["sensor_cfg"] = cfg["sim_cfg"]["sensor_cfg"]
        agent_cls = globals()[cfg["agent_cls"]]
        self.agent = agent_cls(cfg["agent_cfg"])
        self.agent_cls = cfg["agent_cls"]


class TopoNavSceneCLEnv(TopoNavEnv):
    # Scene-level continual-learning variant: one process owns one scene and one JSON bank.

    @staticmethod
    def _safe_scene_id(scene_id: str) -> str:
        return ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in str(scene_id))

    def _scene_storage_path(self, storage_path: str, scene_id: str) -> str:
        import os

        safe_scene_id = self._safe_scene_id(scene_id)
        if '{' in storage_path and '}' in storage_path:
            return storage_path.format(
                scene_id=safe_scene_id,
                instance=self.cfg.get('instance', 0),
                instances=self.cfg.get('instances', 1),
            )
        root, ext = os.path.splitext(storage_path)
        if not ext:
            root, ext = storage_path, '.json'
        return f'{root}_{safe_scene_id}{ext}'

    def _configure_scene_reflection_bank(self, scene_id: str):
        import logging
        import os

        agent_cfg = getattr(self.agent, 'cfg', {})
        storage_key = 'toponav_reflection_bank_storage_path'
        if storage_key in agent_cfg or hasattr(self.agent, 'toponav_reflection_bank'):
            storage_path = self._scene_storage_path(
                str(agent_cfg.get(storage_key, './toponav_reflection_bank.json')),
                scene_id,
            )
            agent_cfg[storage_key] = storage_path

            bank = getattr(self.agent, 'toponav_reflection_bank', None)
            if bank is not None:
                bank.storage_path = storage_path
                bank.load()
            logging.info(f'Scene shard {scene_id} uses TopoNav reflection bank: {storage_path}')

        graph_key = 'toponav_global_graph_storage_path'
        if graph_key in agent_cfg or hasattr(self.agent, 'configure_global_graph_storage'):
            graph_path = self._scene_storage_path(
                str(agent_cfg.get(graph_key, './toponav_global_graph.json')),
                scene_id,
            )
            agent_cfg[graph_key] = graph_path
            if hasattr(self.agent, 'configure_global_graph_storage'):
                self.agent.configure_global_graph_storage(graph_path, scene_id=scene_id)
            logging.info(f'Scene shard {scene_id} uses TopoNav global graph: {graph_path}')

        if bool(agent_cfg.get('topo_memory_enabled', False)) or hasattr(self.agent, 'configure_scene_topo_memory'):
            log_root = os.environ.get('LOG_DIR') or '.'
            run_name = getattr(self, 'outer_run_name', self.cfg.get('name', 'default'))
            memory_dir = str(agent_cfg.get('topo_memory_dir') or os.path.join(log_root, run_name, 'topo_memory'))
            agent_cfg['topo_memory_dir'] = memory_dir
            agent_cfg['scene_id'] = scene_id
            if hasattr(self.agent, 'configure_scene_topo_memory'):
                self.agent.configure_scene_topo_memory(scene_id=scene_id, memory_dir=memory_dir, run_name=run_name)
            logging.info('Scene shard %s uses scene topo memory dir: %s', scene_id, memory_dir)
    def _initialize_experiment(self):
        import gzip
        import json
        import logging
        import os

        self.all_episodes = []
        if self.cfg['dataset'] == 'hm3d_v0.1':
            scene_config_path = 'hm3d_v0.1/hm3d_annotated_basis.scene_dataset_config.json'
            objnav_path = 'objectnav_hm3d_v1'
        elif self.cfg['dataset'] == 'hm3d_v0.2':
            scene_config_path = 'hm3d_v0.2/hm3d_annotated_basis.scene_dataset_config.json'
            objnav_path = 'objectnav_hm3d_v2'
        elif self.cfg['dataset'] == 'mp3d':
            scene_config_path = 'mp3d/mp3d_annotated_basis.scene_dataset_config.json'
            objnav_path = 'mp3d_v0.1'
        else:
            raise ValueError('Dataset type must be hm3d_v0.1, hm3d_v0.2, or mp3d')

        self.sim_cfg['scene_config'] = os.path.join(os.environ.get('DATASET_ROOT'), scene_config_path)
        self.goals = {}
        self.scene_ids = []
        self.scene_episode_indices = {}

        split_content = self.cfg['split'] + '/content'
        content_dir = os.path.join(os.environ.get('DATASET_ROOT'), objnav_path, split_content)
        _scene_files = sorted(os.listdir(content_dir))
        _seed = os.environ.get('SCENE_SHUFFLE_SEED', '')
        if _seed not in ('', '0'):
            import random as _random
            _random.Random(int(_seed)).shuffle(_scene_files)
        for f in _scene_files:
            with gzip.open(os.path.join(content_dir, f), 'rt') as gz:
                js = json.load(gz)
            hsh = f.split('.')[0]
            episodes = js['episodes']
            start_ndx = len(self.all_episodes)
            self.goals[hsh] = js['goals_by_category']
            self.scene_ids.append(hsh)
            self.scene_episode_indices[hsh] = list(range(start_ndx, start_ndx + len(episodes)))
            self.all_episodes += episodes

        self.num_episodes = len(self.all_episodes)
        self.cfg['total_episodes'] = self.num_episodes

        instance = int(self.cfg.get('instance', 0))
        instances = self.cfg.get('instances', 1)
        if instance >= len(self.scene_ids):
            self.episode_indices_to_run = []
            logging.warning(
                f'Scene shard instance {instance} has no scene: '
                f'{len(self.scene_ids)} scenes for {instances} instances.'
            )
            return

        scene_id = self.scene_ids[instance]
        episode_indices = list(self.scene_episode_indices[scene_id])
        if not bool(self.cfg.get('scene_shard_all_episodes', True)):
            limit = int(self.cfg.get('num_episodes', len(episode_indices)))
            episode_indices = episode_indices[:limit]

        self.cfg['scene_shard_id'] = scene_id
        self.cfg['scene_shard_count'] = len(self.scene_ids)
        self.episode_indices_to_run = episode_indices
        self.inner_run_name = '{}_of_{}_{}'.format(self.cfg['instance'], self.cfg['instances'], self._safe_scene_id(scene_id))
        self._configure_scene_reflection_bank(scene_id)
        logging.info(
            f'Scene shard mode enabled: instance {instance}/{instances} '
            f'runs scene {scene_id} with {len(episode_indices)} episodes.'
        )

    def run_experiment(self):
        import logging

        total_episodes = self.cfg.get('total_episodes', self.num_episodes)
        for episode_ndx in self.episode_indices_to_run:
            self.wandb_log_data = {
                'episode_ndx': episode_ndx,
                'instance': self.inner_run_name,
                'total_episodes': total_episodes,
                'task': self.task,
                'task_data': {},
                'spl': 0,
                'goal_reached': False,
            }

            try:
                self._run_episode(episode_ndx)
            except Exception as e:
                from utils import log_exception

                log_exception(e)
                logging.error(f'Failed scene-shard episode {episode_ndx}: {e}')
                if self.simWrapper is not None:
                    self.simWrapper.reset()