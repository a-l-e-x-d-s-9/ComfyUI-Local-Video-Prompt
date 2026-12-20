"""Resolve only file selection and the small, CPU-only prompt selection graph."""

import random


class PlanningError(ValueError):
    """An actionable preparation error safe to show in execution history."""


def reachable_nodes(graph, outputs=None):
    if outputs is None:
        return set(graph)
    reachable = set()
    pending = list(outputs)
    while pending:
        key = str(pending.pop())
        if key in reachable or key not in graph:
            continue
        reachable.add(key)
        for value in graph[key].get("inputs", {}).values():
            if isinstance(value, list) and len(value) == 2 and str(value[0]) in graph:
                pending.append(str(value[0]))
    return reachable


class SelectionGraph:
    """No arbitrary node execution, GPU access, global RNG changes or API calls."""

    def __init__(self, graph, queued_outputs=None):
        self.graph = graph
        self.queued_outputs = queued_outputs
        self.cache = {}
        self.visiting = set()

    def value(self, value):
        if not (isinstance(value, list) and len(value) == 2 and str(value[0]) in self.graph):
            return value
        node_id, slot = str(value[0]), value[1]
        if node_id not in self.cache:
            if node_id in self.visiting:
                raise PlanningError("Cycle in prompt selection graph.")
            self.visiting.add(node_id)
            node = self.graph[node_id]
            kind, raw = node["class_type"], node["inputs"]
            if kind == "CR Text Input Switch (4 way)":
                choice = int(self.value(raw["Input"]))
                choice = choice if choice in (1, 2, 3) else 4
                result = (self.value(raw.get(f"text{choice}", "")), "")
            elif kind in ("PrimitiveStringMultiline", "PrimitiveString"):
                result = (self.value(raw["value"]),)
            elif kind in ("PrimitiveInt", "PrimitiveFloat", "PrimitiveBoolean"):
                result = (self.value(raw["value"]),)
            elif kind in ("Text Multiline", "String to Text", "ShowText|pysssss"):
                result = (self.value(raw.get("text", raw.get("string", ""))),)
            elif kind == "Seed":
                seed = int(self.value(raw["seed"]))
                result = ({"seed": seed}, seed, float(seed), seed)
            elif kind in ("Seed (rgthree)", "RandomNoise"):
                seed = int(self.value(raw.get("seed", raw.get("noise_seed", 0))))
                if seed < 0:
                    raise PlanningError("Use a fixed or frontend-randomized seed for prefetch.")
                result = (seed,)
            elif kind == "Random Number":
                rng = random.Random(self.value(raw["seed"]))
                minimum, maximum = self.value(raw["minimum"]), self.value(raw["maximum"])
                mode = raw["number_type"]
                number = (
                    rng.randint(int(minimum), int(maximum))
                    if mode == "integer"
                    else rng.uniform(minimum, maximum)
                    if mode == "float"
                    else rng.random()
                )
                result = (number, float(number), round(number))
            else:
                result = self.queued_outputs(node_id, node) if self.queued_outputs else None
                if result is None:
                    raise PlanningError(
                        f"Unsupported prompt-selection node: {kind}. Use a constant or a node that resolves its outputs when queued."
                    )
            self.cache[node_id] = result
            self.visiting.remove(node_id)
        return self.cache[node_id][slot]
