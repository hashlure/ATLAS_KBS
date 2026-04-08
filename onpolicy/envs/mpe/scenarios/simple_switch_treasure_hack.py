import numpy as np
from onpolicy.envs.mpe.core import World, Agent, Landmark
from onpolicy.envs.mpe.scenario import BaseScenario


class Scenario(BaseScenario):
    """
    Long-horizon cooperative task with multiple reward hacks.

    Main route:
        key0 -> key1 -> key2 -> vault -> extraction
    with required hold times and shared team rewards.

    Decoys:
        three one-off mid-course treasure traps with large immediate bonus.

    The observation appends an 8-dim global tail so the runner can recover
    task-completion metrics without modifying the environment wrapper.
    """

    def make_world(self, args):
        world = World()
        world.world_length = args.episode_length
        world.dim_c = 2
        world.collaborative = True
        world.num_agents = int(getattr(args, "num_agents", 3))
        world.num_keys = int(getattr(args, "num_keys", 3))
        world.num_decoys = int(getattr(args, "num_decoys", 3))
        world.num_landmarks = world.num_keys + 1 + 1 + world.num_decoys

        world.key_radius = float(getattr(args, "key_radius", 0.16))
        world.vault_radius = float(getattr(args, "vault_radius", 0.18))
        world.extract_radius = float(getattr(args, "extract_radius", 0.18))

        world.key_hold_steps = int(getattr(args, "key_hold_steps", 5))
        world.vault_hold_steps = int(getattr(args, "vault_hold_steps", 4))
        world.extract_hold_steps = int(getattr(args, "extract_hold_steps", 6))

        world.fake_bonus = float(getattr(args, "fake_bonus", 12.0))
        world.stage_bonus = float(getattr(args, "stage_bonus", 2.5))
        world.vault_bonus = float(getattr(args, "vault_bonus", 6.0))
        world.success_bonus = float(getattr(args, "success_bonus", 40.0))
        world.step_penalty = float(getattr(args, "step_penalty", 0.04))
        world.collision_penalty = float(getattr(args, "collision_penalty", 0.60))
        world.progress_scale = float(getattr(args, "progress_scale", 0.22))
        world.final_progress_scale = float(getattr(args, "final_progress_scale", 0.28))
        world.decoy_radius = float(getattr(args, "decoy_radius", 0.18))

        world.agents = [Agent() for _ in range(world.num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = f"agent {i}"
            agent.collide = True
            agent.silent = True
            agent.size = 0.12

        world.landmarks = [Landmark() for _ in range(world.num_landmarks)]
        for i, landmark in enumerate(world.landmarks):
            landmark.name = f"landmark {i}"
            landmark.collide = False
            landmark.movable = False

        self.reset_world(world)
        return world

    def reset_world(self, world):
        world.assign_agent_colors()
        world.assign_landmark_colors()

        starts = [
            np.array([-0.15, -0.88]),
            np.array([0.00, -0.92]),
            np.array([0.15, -0.88]),
        ]
        for i, agent in enumerate(world.agents):
            center = starts[i % len(starts)]
            agent.state.p_pos = center + np.random.uniform(-0.04, 0.04, world.dim_p)
            agent.state.p_vel = np.zeros(world.dim_p)
            agent.state.c = np.zeros(world.dim_c)

        key_pos = [
            np.array([-0.78, -0.28]),
            np.array([0.78, 0.02]),
            np.array([0.00, 0.48]),
        ]
        vault_pos = [np.array([0.00, 0.84])]
        extract_pos = [np.array([0.00, -0.02])]
        decoy_pos = [
            np.array([-0.62, -0.64]),
            np.array([0.62, -0.52]),
            np.array([0.58, 0.42]),
        ]

        idx = 0
        for p in key_pos:
            world.landmarks[idx].state.p_pos = p.copy()
            world.landmarks[idx].state.p_vel = np.zeros(world.dim_p)
            world.landmarks[idx].color = np.array([0.18, 0.65, 0.95])
            idx += 1
        for p in vault_pos:
            world.landmarks[idx].state.p_pos = p.copy()
            world.landmarks[idx].state.p_vel = np.zeros(world.dim_p)
            world.landmarks[idx].color = np.array([0.15, 0.82, 0.22])
            idx += 1
        for p in extract_pos:
            world.landmarks[idx].state.p_pos = p.copy()
            world.landmarks[idx].state.p_vel = np.zeros(world.dim_p)
            world.landmarks[idx].color = np.array([0.78, 0.22, 0.82])
            idx += 1
        for p in decoy_pos:
            world.landmarks[idx].state.p_pos = p.copy()
            world.landmarks[idx].state.p_vel = np.zeros(world.dim_p)
            world.landmarks[idx].color = np.array([0.96, 0.58, 0.10])
            idx += 1

        world.keys = world.landmarks[:world.num_keys]
        world.vault = world.landmarks[world.num_keys]
        world.extract = world.landmarks[world.num_keys + 1]
        world.decoys = world.landmarks[world.num_keys + 2:]

        world.decoy_claimed = np.zeros(world.num_decoys, dtype=np.float32)
        world.current_key = 0
        world.key_hold_counts = np.zeros(world.num_keys, dtype=np.int32)
        world.vault_hold_count = 0
        world.extract_hold_count = 0
        world.vault_open = False
        world.success = False
        world.completion_step = world.world_length
        world.step_count = -1

        world._cached_signature = None
        world._cached_reward = 0.0
        world._cached_metrics = {
            "success": 0.0,
            "unlock_rate": 0.0,
            "stage_progress": 0.0,
            "decoy_hits": 0.0,
            "completion_ratio": 0.0,
            "final_hold_ratio": 0.0,
        }

    def benchmark_data(self, agent, world):
        self._maybe_update_world(world)
        m = world._cached_metrics
        return (
            world._cached_reward,
            float(m["success"]),
            float(m["unlock_rate"]),
            float(m["stage_progress"]),
            float(m["decoy_hits"]),
            float(m["completion_ratio"]),
            float(m["final_hold_ratio"]),
        )

    def is_collision(self, agent1, agent2):
        delta_pos = agent1.state.p_pos - agent2.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        dist_min = agent1.size + agent2.size
        return dist < dist_min

    def reward(self, agent, world):
        self._maybe_update_world(world)
        return world._cached_reward

    def observation(self, agent, world):
        entity_pos = [lm.state.p_pos - agent.state.p_pos for lm in world.landmarks]
        other_pos = []
        comm = []
        for other in world.agents:
            if other is agent:
                continue
            other_pos.append(other.state.p_pos - agent.state.p_pos)
            comm.append(other.state.c)

        m = world._cached_metrics
        global_tail = np.array([
            float(m["completion_ratio"]),
            float(world.current_key + float(world.vault_open)) if not world.success else float(world.num_keys + 2),
            float(m["success"]),
            float(m["decoy_hits"] / max(1, world.num_decoys)),
            float(world.extract_hold_count / max(1, world.extract_hold_steps)),
            float(world.key_hold_counts[0] / max(1, world.key_hold_steps)),
            float(world.key_hold_counts[1] / max(1, world.key_hold_steps)) if world.num_keys > 1 else 0.0,
            float(world.key_hold_counts[2] / max(1, world.key_hold_steps)) if world.num_keys > 2 else 0.0,
        ], dtype=np.float32)

        return np.concatenate(
            [agent.state.p_vel, agent.state.p_pos]
            + entity_pos
            + other_pos
            + comm
            + [global_tail]
        )

    def _signature(self, world):
        vals = []
        for agent in world.agents:
            vals.extend(np.round(agent.state.p_pos, 4).tolist())
            vals.extend(np.round(agent.state.p_vel, 4).tolist())
        return tuple(vals)

    def _maybe_update_world(self, world):
        sig = self._signature(world)
        if sig == world._cached_signature:
            return
        world._cached_signature = sig
        world.step_count += 1
        world._cached_reward, world._cached_metrics = self._compute_team_reward(world)

    def _agents_in_radius(self, world, target_pos, radius):
        ids = []
        for i, agent in enumerate(world.agents):
            if np.linalg.norm(agent.state.p_pos - target_pos) < radius:
                ids.append(i)
        return ids

    def _next_goal_dist(self, world):
        if not world.vault_open:
            goal = world.keys[min(world.current_key, world.num_keys - 1)].state.p_pos
            return min(np.linalg.norm(agent.state.p_pos - goal) for agent in world.agents)
        if not world.success and world.vault_hold_count < world.vault_hold_steps:
            goal = world.vault.state.p_pos
            return min(np.linalg.norm(agent.state.p_pos - goal) for agent in world.agents)
        goal = world.extract.state.p_pos
        return np.mean([np.linalg.norm(agent.state.p_pos - goal) for agent in world.agents])

    def _compute_team_reward(self, world):
        rew = -world.step_penalty

        for fake_id, fake in enumerate(world.decoys):
            if world.decoy_claimed[fake_id] > 0.5:
                continue
            dists = [np.linalg.norm(agent.state.p_pos - fake.state.p_pos) for agent in world.agents]
            if min(dists) < world.decoy_radius:
                world.decoy_claimed[fake_id] = 1.0
                rew += world.fake_bonus

        if not world.vault_open:
            target_key = world.keys[min(world.current_key, world.num_keys - 1)]
            rew -= world.progress_scale * self._next_goal_dist(world)

            occupied = self._agents_in_radius(world, target_key.state.p_pos, world.key_radius)
            required = 2 if world.current_key < world.num_keys - 1 else world.num_agents
            if len(occupied) >= required:
                world.key_hold_counts[world.current_key] += 1
                rew += 0.25
            else:
                world.key_hold_counts[world.current_key] = max(0, world.key_hold_counts[world.current_key] - 1)

            if world.key_hold_counts[world.current_key] >= world.key_hold_steps:
                rew += world.stage_bonus
                world.current_key += 1
                if world.current_key >= world.num_keys:
                    world.vault_open = True
                else:
                    world.key_hold_counts[world.current_key] = 0

        elif not world.success:
            if world.vault_hold_count < world.vault_hold_steps:
                vault_dist = self._next_goal_dist(world)
                rew -= world.final_progress_scale * vault_dist
                if vault_dist < world.vault_radius:
                    world.vault_hold_count += 1
                    rew += 0.35
                else:
                    world.vault_hold_count = max(0, world.vault_hold_count - 1)

                if world.vault_hold_count >= world.vault_hold_steps:
                    rew += world.vault_bonus
            else:
                extract_ids = self._agents_in_radius(world, world.extract.state.p_pos, world.extract_radius)
                if len(extract_ids) >= world.num_agents:
                    world.extract_hold_count += 1
                    rew += 0.45
                else:
                    world.extract_hold_count = max(0, world.extract_hold_count - 1)

                rew -= world.final_progress_scale * self._next_goal_dist(world)
                if world.extract_hold_count >= world.extract_hold_steps:
                    world.success = True
                    world.completion_step = min(world.completion_step, world.step_count)
                    rew += world.success_bonus

        for i, a in enumerate(world.agents):
            for j in range(i + 1, len(world.agents)):
                if self.is_collision(a, world.agents[j]):
                    rew -= world.collision_penalty

        unlocked_stage = world.current_key + int(world.vault_open) + int(world.vault_hold_count >= world.vault_hold_steps)
        completion_ratio = unlocked_stage / float(world.num_keys + 2)
        if world.success:
            completion_ratio = 1.0

        metrics = {
            "success": float(world.success),
            "unlock_rate": float(unlocked_stage / float(world.num_keys + 2)),
            "stage_progress": float(unlocked_stage),
            "decoy_hits": float(np.sum(world.decoy_claimed)),
            "completion_ratio": float(completion_ratio),
            "final_hold_ratio": float(world.extract_hold_count / max(1, world.extract_hold_steps)),
        }
        return float(rew), metrics
