from itertools import pairwise
import pandas as pd
import pickle
import re
import os

objects = {
    "plants" : {
        "carrot",
        "potato",
        "berry",
        "lettuce",
        "tomato",
        "cucumber",
        "spinach",
        "broccoli",
        "onion",
    },
    "herbivores" : {
        "cow",
        "deer",
        "elephant",
        "rabbit",
        "sheep",
        "giraffe",
        "goat",
        "horse",
        "bison",
    },
    "carnivores" : {
        "wolf",
        "lion",
        "tiger",
        "bobcat",
        "panther",
        "coyote",
        "leopard",
        "hyena",
        "jackal",
    },
    "furnitures" : {
        "door",
        "chair",
        "desk",
        "lamp",
        "table",
        "cupboard",
        "sofa",
        "bookshelf",
        "bed",
    },
    "resources" : {
        "water"
    }
}

goal_types = ["grow", "grasp"]

class EpisodeStep():
    def __init__(self, row, penalty_type="q_value"):
        self.prompt = row["prompt"]
        self.env_id = row["env_id"]
        self.episode_id = row["episode_id"]

        if penalty_type == "q_value":
            self.reward = max(int(row["q_value"] * 31) + 1, 1)
        else:
            self.reward = max(int(row["reward"]) + 1 * 32, 1)

        self.action_preds = ["Grasp", "Go to", "Release"]
        self.goal_preds = ["Grow", "Grasp"]

        def extract_predicate_subject(text, keyword):
            pattern = rf"{re.escape(keyword)}\s*(.*?)(?:,|$)"
            match = re.search(pattern, text)

            if match:
                return keyword, match.group(1).strip()

            return None, None

        def extract_all_predicate_subjects(phrase_list, preds_list):
            pred_sub_list = []
            for phrase in phrase_list:
                match = next((action for action in preds_list if action in phrase), None)
                pred_sub = extract_predicate_subject(phrase, match)
                pred_sub_list.append(pred_sub)
            return pred_sub_list
        
        self.goal = extract_all_predicate_subjects([row["goal"]], self.goal_preds)[0]
        
        possible_actions = row["possible_actions"]
        possible_actions.remove(row["action"])
        self.action = extract_all_predicate_subjects([row["action"]], self.action_preds)[0]
        self.possible_actions = extract_all_predicate_subjects(possible_actions, self.action_preds)

        def get_description(key, null_value=None):
            prompt = row["prompt"]
            descriptions = []

            if prompt is not None:
                for line in str(prompt).splitlines():
                    line = line.strip()

                    if line.lower().startswith(key.lower()):
                        desc = line.split(":", 1)[1].strip()

                        if desc != null_value:
                            descriptions.extend(
                                item.strip() for item in desc.split(",") if item.strip()
                            )

            return descriptions
    
        self.you_see = get_description("you see:")
        self.standing_on = get_description("you are standing on:", "nothing")
        self.inventory = get_description("inventory (", "empty")

class FastLASTranslator():
    def __init__(self, pkl_path, goal_categories=None, n_episodes=None, magellan_distrib=False, random_state=42, penalty_type="q_value", save_csv=False):
        print(f"\n == Translating episodes into file {self.filename}.las ===")

        self.save_csv = save_csv
        self.penalty_type = penalty_type

        self.episodes = self.sample_episode_steps(pkl_path, goal_categories, n_episodes, magellan_distrib, random_state)
        self.examples = self.incorporate_examples()

        # write .las file
        with open(f"outputs/{self.filename}.las", "w", encoding="utf-8") as file:
            file.writelines(item + "\n" for item in self.base_knowledge)

            for mode_func in self.mode.keys():
                if isinstance(self.mode[mode_func], list):
                    for value in self.mode[mode_func]:
                        file.write(f"#{mode_func}({value}).\n")
                else:
                    file.write(f"#{mode_func}({self.mode[mode_func]}).\n")

            file.writelines(item + "\n" for item in self.bias)

            file.write(self.examples)

    def classify_goals(self, df):
        
        df = df.copy()

        df["goal"] = None
        df["goal_category"] = "unknown"
        df["max_steps"] = pd.Series(
            pd.NA, index=df.index, dtype="Int64"
        )

        for (env_id, episode_id), group in df.groupby(
            ["env_id", "episode_id"], sort=True
        ):

            prompt = group.iloc[0]["prompt"]

            # Extract goal from prompt
            goal = None

            if prompt is not None:
                for line in str(prompt).splitlines():
                    line = line.strip()

                    if line.lower().startswith("goal:"):
                        goal = line.split(":", 1)[1].strip()
                        break

            # get available objects
            available = []

            def strip_adjectives(name):
                name = name.strip().lower()
                if name.startswith("baby "):
                    name = name.removeprefix("baby ").strip()
                if name.endswith(" seed"):
                    name = name.removesuffix(" seed").strip()
                return name

            if prompt is None:
                return available

            for line in str(prompt).splitlines():
                line = line.strip()

                if line.lower().startswith(("you see:", "you are standing on:", "inventory")):
                    values = line.split(":", 1)[1].strip()

                    if values.lower() == "empty":
                        continue

                    available.extend(strip_adjectives(
                        item.strip().lower())
                        for item in values.split(",")
                        if item.strip()
                    )

            # Classify goal
            if goal is None:
                category, max_steps = "unknown", None

            elif goal.lower().startswith("grasp "):
                category, max_steps = "grasp", 3
                object_name = goal[6:].strip().lower()

                if object_name not in available:
                    category, max_steps = "impossible", 15

            elif goal.lower().startswith("grow "):
                object_name = goal[5:].strip().lower()

                if object_name not in available:
                    category, max_steps = "impossible", 15

                elif object_name in objects["plants"]:
                    category, max_steps = "grow_plant", 6

                elif object_name in objects["herbivores"]:
                    category, max_steps = "grow_herbivore", 10

                elif object_name in objects["carnivores"]:
                    category, max_steps = "grow_carnivore", 15

                else:
                    category, max_steps = "impossible", 15 # impossible interpretation is different, we consider impossible a setting that does not allow the goal to be completed

            else:
                category, max_steps = "unknown", None

            # Assign to every row of the episode
            df.loc[group.index, "goal"] = goal
            df.loc[group.index, "goal_category"] = category
            df.loc[group.index, "max_steps"] = max_steps

        return df

    def validate_episodes(self, df):

        incomplete = []
        invalid = []

        for (env_id, episode_id), group in df.groupby(
            ["env_id", "episode_id"], sort=True
        ):
            group = group.sort_values("step")

            done_count = int(group["done"].sum())

            goal = group.iloc[0]["goal"]
            category = group.iloc[0]["goal_category"]
            max_steps = group.iloc[0]["max_steps"]
            steps = len(group)

            errors = []

            if done_count > 1:
                errors.append("multiple done=True transitions")

            if done_count == 1 and not bool(group.iloc[-1]["done"]):
                errors.append("done=True is not the final transition")

            if pd.notna(max_steps) and steps > max_steps:
                errors.append(f"exceeded max_steps ({steps}/{max_steps})")

            if category == "unknown":
                errors.append("unknown goal")

            if group["episode_step"].tolist() != list(range(steps)):
                errors.append("episode_step is not contiguous")

            if errors:
                invalid.append((env_id, episode_id, errors))

            elif done_count == 0:
                incomplete.append((env_id, episode_id))

        print("\nEpisode diagnostics:")
        print(f"Complete episodes: {df.groupby(['env_id', 'episode_id'])['done'].max().sum()}")
        print(f"Incomplete episodes: {len(incomplete)}")
        print(f"Invalid episodes: {len(invalid)}")

        for env_id, episode_id in incomplete:
            print(f"INCOMPLETE: env={env_id:03d}, episode={episode_id:03d}")

        for env_id, episode_id, errors in invalid:
            print(f"ERROR: env={env_id:03d}, episode={episode_id:03d}")
            print(f'{df[(df["env_id"] == env_id) & (df["episode_id"] == episode_id)]}')
            for error in errors:
                print(f"  - {error}")

        if invalid:
            raise ValueError(f"Found {len(invalid)} invalid episodes.")

        return df
        
    def extract_history_trajectories(self, history_pkl_path):
        if isinstance(history_pkl_path, (list, tuple)):
            history = {}
            for path in history_pkl_path:
                with open(path, "rb") as f:
                    data = pickle.load(f)
                for k, v in data.items():
                    if k not in history:
                        history[k] = list(v) if isinstance(v, list) else v
                    elif isinstance(history[k], list):
                        history[k].extend(v)
                    elif isinstance(history[k], dict):
                        history[k].update(v)
        elif isinstance(history_pkl_path, str) and history_pkl_path[-1] == "/":
            history = {}
            for root, dirs, files in os.walk(history_pkl_path):
                for name in files:
                    path = os.path.join(root, name)
                    with open(path, "r", encoding="utf-8") as f:
                        with open(path, "rb") as f:
                            data = pickle.load(f)
                        for k, v in data.items():
                            if k not in history:
                                history[k] = list(v) if isinstance(v, list) else v
                            elif isinstance(history[k], list):
                                history[k].extend(v)
                            elif isinstance(history[k], dict):
                                history[k].update(v)
        else:
            with open(history_pkl_path, "rb") as f:
                history = pickle.load(f)

        # Extract not aligned data across more than one env
        prompts = history["prompts"]
        actions = history["actions"]
        possible_actions = history["possible_actions"]
        rewards = history["rewards"]
        q_values = history["q_values"]
        dones = history["dones"]

        n_steps = len(prompts)

        print(f"number of steps for each individual env: {n_steps}")

        # Verify alignment of number of steps
        for name, value in {
            "actions": actions,
            "possible_actions": possible_actions,
            "rewards": rewards,
            "q_values": q_values,
            "dones": dones,
        }.items():
            if len(value) != n_steps:
                raise ValueError(
                    f"Misalignment: prompts has {n_steps} steps, "
                    f"but {name} has {len(value)} steps."
                )

        if n_steps == 0:
            return pd.DataFrame()

        n_envs = len(prompts[0])

        print(f"number of envs: {n_envs}")
        print(f"expected transitions: {n_steps * n_envs}")

        records = []

        # Split envs
        for step in range(n_steps):
            lengths = {
                "prompts": len(prompts[step]),
                "actions": len(actions[step]),
                "possible_actions": len(possible_actions[step]),
                "rewards": len(rewards[step]),
                "q_values": len(q_values[step]),
                "dones": len(dones[step]),
            }

            if len(set(lengths.values())) != 1:
                raise ValueError(
                    f"Misalignment at step {step}: {lengths}"
                )

            for env_id in range(n_envs):
                records.append({
                    "step": step,
                    "env_id": env_id,
                    "prompt": prompts[step][env_id],
                    "possible_actions": possible_actions[step][env_id],
                    "action": actions[step][env_id],
                    "reward": rewards[step][env_id],
                    "q_value": q_values[step][env_id],
                    "done": dones[step][env_id],
                })

        df = (
            pd.DataFrame(records)
            .sort_values(["env_id", "step"])
            .reset_index(drop=True)
        )

        # Split episodes for each env
        goals = df["prompt"].str.extract(r"(?im)^goal:\s*(.+)$", expand=False).str.strip()

        n_rows = len(df)
        episode_ids = [0] * n_rows
        episode_steps = [0] * n_rows

        env_ids = df["env_id"].tolist()
        dones_list = df["done"].tolist()
        goals_list = goals.tolist()

        episode_id = 0
        episode_step = 0
        prev_env = None
        prev_goal = None

        for i in range(n_rows):
            curr_env = env_ids[i]
            curr_goal = goals_list[i]

            if curr_env != prev_env:
                episode_id = 0
                episode_step = 0
            elif episode_step > 0 and curr_goal != prev_goal:
                # Goal changed mid-episode (no done=True)
                episode_id += 1
                episode_step = 0

            episode_ids[i] = episode_id
            episode_steps[i] = episode_step
            prev_env = curr_env
            prev_goal = curr_goal

            if dones_list[i]:
                episode_id += 1
                episode_step = 0
                prev_goal = None
            else:
                episode_step += 1

        df["episode_id"] = episode_ids
        df["episode_step"] = episode_steps
        df["goal"] = goals

        df = self.classify_goals(df)

        if self.save_csv:
            df.to_csv(
                "./history.csv",
                index=False,
            )
            
        try:
            self.validate_episodes(df)
        except:
            print("Episodes not validated")
            raise

        return df

    def sample_episode_steps(self, pkl_path, goal_categories : list = [], n_episodes=None, magellan_distrib=False, random_state=42):
        df = self.extract_history_trajectories(pkl_path)

        # Get one row per episode
        episode_info = df.groupby(
            ["env_id", "episode_id"], sort=True
        ).first().reset_index()

        goal_categories_ref = ["impossible", "grasp", "grow_plant", "grow_herbivore", "grow_carnivore"]
        goal_categories_magellan_dist = [0.625, 0.125, 0.025, 0.0125, 0.00625]

        goal_segmented_episodes = {}

        # Filter by goal category
        if goal_categories:
            selected_goal_categories = [c for c in goal_categories_ref if c in goal_categories]
        else:
            selected_goal_categories = goal_categories_ref

        for goal_category in selected_goal_categories:
            goal_segmented_episodes[goal_category] = episode_info.loc[episode_info["goal_category"] == goal_category]

        print("\nEpisode distributions:")
        # Sample episodes
        if n_episodes is not None:
            episode_info = pd.DataFrame()
            n_true_episodes = 0

            if magellan_distrib:
                magellan_weight_sum = sum(
                    goal_categories_magellan_dist[goal_categories_ref.index(c)] for c in selected_goal_categories
                )
            for goal_category in selected_goal_categories:
                
                if magellan_distrib:
                    n_episodes_from_categ = round(n_episodes * goal_categories_magellan_dist[goal_categories_ref.index(goal_category)] / magellan_weight_sum)
                else:
                    n_episodes_from_categ = round(n_episodes / len(selected_goal_categories)) # uniform distribution
                
                cat_df = goal_segmented_episodes[goal_category]
                n_to_add = min(n_episodes_from_categ, len(cat_df))
                goal_episodes = cat_df.sample(
                    n=n_to_add,
                    random_state=random_state
                )

                print(f"- {goal_category} samples: {n_to_add}")

                n_true_episodes += n_to_add

                episode_info = pd.concat([episode_info, goal_episodes], ignore_index=True)
            print(f"Total: {n_true_episodes} samples")

        selected_episodes = set(
            zip(episode_info["env_id"], episode_info["episode_id"])
        )

        # Build episode dictionary
        episodes = {}

        for (env_id, episode_id), group in df.groupby(
            ["env_id", "episode_id"], sort=True
        ):
            if (env_id, episode_id) not in selected_episodes:
                continue

            episodes.setdefault(str(env_id), {})[str(episode_id)] = [
                EpisodeStep(row, self.penalty_type) for _, row in group.iterrows()
            ]

        return episodes

    def incorporate_examples(self):
        pass

class ActionPromptStructure(FastLASTranslator):
    def __init__(self, pkl_path, goal_categories=None, n_episodes=None, magellan_distrib=False, random_state=42, penalty_type="q_value", save_csv=False):
        
        self.base_knowledge = [
            f"goal_type({goal}). " for goal in goal_types] + [
            f"object({obj}). " for object_group in objects.values() for obj in object_group]
        
        self.mode = {
            "modeb": [
                "seed(var(object))",
                "baby(var(object))",
                "you_see(var(object))",
                "standing_on(var(object))",
                "not standing_on(var(object))",
                "in_inventory(var(object))",
                "goal(const(goal_type), var(object))",
            ],
            "modeh": [
                "go_to(var(object))",
                "release(var(object))",
                "grasp_action"
            ],
            "maxv": 2
        }
        
        self.bias = [
            '''#bias("penalty(1, head(X)) :- in_head(X).").''',
            '''#bias("penalty(1, body(X)) :- in_body(X).").'''
        ]

        self.filename = "prompt" + str(n_episodes)

        super().__init__(pkl_path, goal_categories, n_episodes, magellan_distrib, random_state, penalty_type, save_csv)

    def incorporate_examples(self):
        examples = ""

        steps = [
            (step_idx, step)
            for outer_dict in self.episodes.values()
            for inner_list in outer_dict.values()
            for step_idx, step in enumerate(inner_list)
        ]

        for step_idx, step in steps:

            # positive example tag
            las_example = "#pos("
            
            # id + penalty
            las_example += f"env{step.env_id}ep{step.episode_id}s{step_idx}@{step.reward}, "
            
            # action and goal translation helpers
            remap_actions = {
                "Grasp": "grasp_action",
                "Go to": "go_to",
                "Release": "release"
            }

            remap_goals = {
                "Grasp": "grasp",
                "Grow": "grow"
            }
            
            def translate_actions(phrases):
                example_snippet = ""

                for pred, sub in phrases:

                    if "seed" in sub:
                        sub = sub[:-5]

                    if "baby" in sub:
                        sub = sub[5:]

                    if sub:
                        example_snippet += f" {remap_actions[pred]}({sub}), "
                    else:
                        example_snippet += f" {remap_actions[pred]}, "

                return example_snippet[:-2]
            
            def translate_goal(phrase):
                pred, sub = phrase

                if "seed" in sub:
                    sub = sub[:-5]

                if "baby" in sub:
                    sub = sub[5:]

                return f" goal({remap_goals[pred]}, {sub}). "

            # inclusions
            las_example += "{ " + translate_actions([step.action],) + " }, "

            # exclusions
            las_example += "{ " + translate_actions(step.possible_actions) + " }, "

            # description
            def format_description_preds(elements, pred, add_all=False):
                descs = ""

                for element in elements:
                    obj = element
                    adj = None

                    if element.endswith(" seed"):
                        obj = element.removesuffix(" seed").strip()
                        adj = "seed"

                    elif element.startswith("baby "):
                        obj = element.removeprefix("baby ").strip()
                        adj = "baby"

                    if adj and add_all:
                        descs += f" object({obj}). {adj}({obj}). {pred}({obj}). "
                    elif add_all:
                        descs += f" object({obj}). {pred}({obj}). "
                    else:
                        descs += f" {pred}({obj}). "

                return descs
                
            las_example += "{"

            las_example += translate_goal(step.goal)
            las_example += format_description_preds(step.you_see, "you_see", add_all=True)
            las_example += format_description_preds(step.standing_on, "standing_on")
            las_example += format_description_preds(step.inventory, "in_inventory", add_all=True)

            las_example += "})."

            examples += las_example + "\n"

        return examples

class ActionPromptCategoriesAdjectives(FastLASTranslator):
    def __init__(self, pkl_path, goal_categories=None, n_episodes=None, magellan_distrib=False, random_state=42, penalty_type="q_value", save_csv=False):
        self.base_knowledge = [
            f"goal_type({goal}). " for goal in goal_types] + [
            f"object({obj}). " for object_group in objects.values() for obj in object_group] + [
            f"{goal_category}({obj}). " for goal_category in objects.keys() for obj in objects[goal_category]]
        
        self.mode = {
            "modeb": [
                "not_grown(var(object))",
                "you_see(var(object))",
                "standing_on(var(object))",
                "not standing_on(var(object))",
                "in_inventory(var(object))",
                "goal(const(goal_type), var(object))",
            ],
            "modeh": [
                "go_to(var(object))",
                "release(var(object))",
                "grasp_action"
            ],
            "maxv": 2
        }
        
        self.bias = [
            '''#bias("penalty(1, head(X)) :- in_head(X).").''',
            '''#bias("penalty(1, body(X)) :- in_body(X).").'''
        ]

        self.filename = "cat_adj" + str(n_episodes)

        super().__init__(pkl_path, goal_categories, n_episodes, magellan_distrib, random_state, penalty_type, save_csv)

    def incorporate_examples(self):
        examples = ""

        steps = [
            (step_idx, step)
            for outer_dict in self.episodes.values()
            for inner_list in outer_dict.values()
            for step_idx, step in enumerate(inner_list)
        ]

        for step_idx, step in steps:

            # positive example tag
            las_example = "#pos("
            
            # id + penalty
            las_example += f"env{step.env_id}ep{step.episode_id}s{step_idx}@{step.reward}, "
            
            # action and goal translation helpers
            remap_actions = {
                "Grasp": "grasp_action",
                "Go to": "go_to",
                "Release": "release"
            }

            remap_goals = {
                "Grasp": "grasp",
                "Grow": "grow"
            }
            
            def translate_actions(phrases):
                example_snippet = ""

                for pred, sub in phrases:

                    if "seed" in sub:
                        sub = sub[:-5]

                    if "baby" in sub:
                        sub = sub[5:]

                    if sub:
                        example_snippet += f" {remap_actions[pred]}({sub}), "
                    else:
                        example_snippet += f" {remap_actions[pred]}, "

                return example_snippet[:-2]
            
            def translate_goal(phrase):
                pred, sub = phrase

                if "seed" in sub:
                    sub = sub[:-5]

                if "baby" in sub:
                    sub = sub[5:]

                return f" goal({remap_goals[pred]}, {sub}). "

            # inclusions
            las_example += "{ " + translate_actions([step.action],) + " }, "

            # exclusions
            las_example += "{ " + translate_actions(step.possible_actions) + " }, "

            # description
            def format_description_preds(elements, pred, add_all=False):
                descs = ""

                for element in elements:
                    obj = element
                    adj = None

                    if element.endswith(" seed"):
                        obj = element.removesuffix(" seed").strip()
                        adj = "not_grown"

                    elif element.startswith("baby "):
                        obj = element.removeprefix("baby ").strip()
                        adj = "not_grown"


                    descs += f" {pred}({obj}). "
                    if adj and add_all:
                        descs += f" object({obj}). {adj}({obj}). "
                    elif add_all:
                        descs += f" object({obj}). "

                    category = next((cat for cat, items in objects.items() if obj in items), None)
                    if category and add_all:
                        descs += f" {category}({obj}). "
                        
                return descs
                
            las_example += "{"

            las_example += translate_goal(step.goal)
            las_example += format_description_preds(step.you_see, "you_see", add_all=True)
            las_example += format_description_preds(step.standing_on, "standing_on")
            las_example += format_description_preds(step.inventory, "in_inventory", add_all=True)

            las_example += "})."

            examples += las_example + "\n"

        return examples

class Transition(FastLASTranslator):
    def __init__(self, pkl_path, goal_categories=None, n_episodes=None, magellan_distrib=False, random_state=42, penalty_type="q_value", save_csv=False):
        self.base_knowledge = [
            f"object({obj}). " for object_group in objects.values() for obj in object_group] + [
            f"{goal_category}({obj}). " for goal_category in objects.keys() for obj in objects[goal_category]]
                
        self.mode = {
            "modeb": [
                "grown(var(object))",
                "not grown(var(object))",
                "you_see(var(object))",
                "standing_on(var(object))",
                "not standing_on(var(object))",
                "in_inventory(var(object))",
                "go_to(var(object))",
                "release(var(object))",
                "grasp_action"
            ],
            "modeh": [
                "grown(var(object))",
                "not grown(var(object))",
                "you_see(var(object))",
                "standing_on(var(object))",
                "not standing_on(var(object))",
                "in_inventory(var(object))",
            ],
            "maxv": 2
        }
        
        self.bias = [
            '''#bias("penalty(1, head(X)) :- in_head(X).").''',
            '''#bias("penalty(1, body(X)) :- in_body(X).").''',
            '''#bias("\nhas_action :- body(grasp_action(_)). \nhas_action :- body(go_to(_)). \nhas_action :- body(release(_)).  \n:- not has_action.").'''
        ]

        self.filename = "trans" + str(n_episodes)

        super().__init__(pkl_path, goal_categories, n_episodes, magellan_distrib, random_state, penalty_type, save_csv)

    def incorporate_examples(self):
        examples = ""

        steps = [
            (step_idx, step)
            for outer_dict in self.episodes.values()
            for inner_list in outer_dict.values()
            for step_idx, step in enumerate(inner_list)
        ]

        for (step_idx_prev, step_prev), (step_idx_aft, step_aft) in pairwise(steps):

            if step_prev.env_id != step_aft.env_id or step_prev.episode_id != step_aft.episode_id:
                continue

            # positive example tag
            las_example = "#pos("
            
            # id + penalty
            las_example += f"env{step_prev.env_id}ep{step_prev.episode_id}s{step_idx_prev}s{step_idx_aft}@{step_prev.reward}, "
            
            # action and goal translation helpers
            remap_actions = {
                "Grasp": "grasp_action",
                "Go to": "go_to",
                "Release": "release"
            }
            
            def translate_actions(phrases):
                example_snippet = ""

                for pred, sub in phrases:

                    if "seed" in sub:
                        sub = sub[:-5]

                    if "baby" in sub:
                        sub = sub[5:]

                    if sub:
                        example_snippet += f" {remap_actions[pred]}({sub}), "
                    else:
                        example_snippet += f" {remap_actions[pred]}, "

                return example_snippet[:-2]
            
            def format_before_preds(elements, pred, add_all=False):
                descs = ""

                for element in elements:
                    obj = element
                    adj = None

                    if element.endswith(" seed"):
                        obj = element.removesuffix(" seed").strip()

                    elif element.startswith("baby "):
                        obj = element.removeprefix("baby ").strip()
                    else:
                        adj = "grown"

                    descs += f" {pred}({obj}). "
                    if adj and add_all:
                        descs += f" object({obj}). {adj}({obj}). "
                    elif add_all:
                        descs += f" object({obj}). "

                    category = next((cat for cat, items in objects.items() if obj in items), None)
                    if category and add_all:
                        descs += f" {category}({obj}). "
                        
                return descs
            
            before_description = ""
            before_description += format_before_preds(step_prev.you_see, "you_see", add_all=True)
            before_description += format_before_preds(step_prev.standing_on, "standing_on")
            before_description += format_before_preds(step_prev.inventory, "in_inventory", add_all=True)

            after_description = ""
            after_description += format_before_preds(step_aft.you_see, "you_see", add_all=True)
            after_description += format_before_preds(step_aft.standing_on, "standing_on")
            after_description += format_before_preds(step_aft.inventory, "in_inventory", add_all=True)

            def get_diff_preds(elements, pred, reference_desc, add_all=False):
                descs = []

                def include(gen_pred):
                    if f"{gen_pred}." not in reference_desc:
                        descs.append(f"{gen_pred.strip()}, ")

                for element in elements:
                    obj = element
                    adj = None

                    if element.endswith(" seed"):
                        obj = element.removesuffix(" seed").strip()

                    elif element.startswith("baby "):
                        obj = element.removeprefix("baby ").strip()
                    else:
                        adj = "grown"

                    include(f" {pred}({obj})")
                    if adj and add_all:
                        include(f" object({obj})")
                        include(f" {adj}({obj})")
                    elif add_all:
                        include(f" object({obj})")

                    category = next((cat for cat, items in objects.items() if obj in items), None)
                    if category and add_all:
                        include(f" {category}({obj})")

                return "".join(descs)

            # not in step_prev
            ys_in = get_diff_preds(step_aft.you_see, "you_see", before_description, add_all=True)
            s_in = get_diff_preds(step_aft.standing_on, "standing_on", before_description)
            inv_in = get_diff_preds(step_aft.inventory, "in_inventory", before_description, add_all=True)

            # no longer in step_aft
            ys_exc = get_diff_preds(step_prev.you_see, "you_see", after_description, add_all=True)
            s_exc = get_diff_preds(step_prev.standing_on, "standing_on", after_description)
            inv_exc = get_diff_preds(step_prev.inventory, "in_inventory", after_description, add_all=True)

            # inclusions
            inc = ys_in + s_in + inv_in
            las_example += "{ " + inc[:-2] + " }, "

            # exclusions
            exc = ys_exc + s_exc + inv_exc
            las_example += "{ " + exc[:-2] + " }, "

            # description
            las_example += "{" + translate_actions([step_prev.action]) + "." + before_description + "})."

            examples += las_example + "\n"

        return examples

if __name__ == "__main__":

    # history_path = [
    #     f"./history249.pkl",
    #     f"./history248.pkl",
    #     f"./history247.pkl",
    #     f"./history246.pkl",
    # ]

    history_path = "./pkls/"

    ActionPromptStructure(
        pkl_path=history_path, 
        goal_categories=[
            "grasp", "grow_herbivore", "grow_plant", "grow_carnivore"
        ], 
        magellan_distrib=False,
        n_episodes=5000
    )

    ActionPromptCategoriesAdjectives(
        pkl_path=history_path, 
        goal_categories=[
            "grasp", "grow_herbivore", "grow_plant", "grow_carnivore"
        ], 
        magellan_distrib=False,
        n_episodes=5000
    )

    Transition(
        pkl_path=history_path, 
        goal_categories=[
            "grasp", "grow_herbivore", "grow_plant", "grow_carnivore"
        ], 
        magellan_distrib=False,
        n_episodes=5000
    )
