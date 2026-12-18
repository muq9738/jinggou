"""UAVTools Taxonomy v1 and FrameTrail realworld layer mapping."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SemanticClass:
    id: int
    key: str
    name_zh: str
    default_frametrail_layer: int
    rgb: tuple[int, int, int]


TAXONOMY_V1: tuple[SemanticClass, ...] = (
    SemanticClass(0, "unknown", "未知/遮挡/低置信度", 0, (45, 45, 50)),
    SemanticClass(1, "ground_terrain", "裸地/地形/农田", 0, (160, 140, 100)),
    SemanticClass(2, "road_paved", "道路/巷道/硬化地面", 0, (140, 145, 165)),
    SemanticClass(3, "courtyard_wall", "院落/围墙/低矮附属设施", 0, (215, 185, 130)),
    SemanticClass(4, "water", "水体", 0, (55, 145, 225)),
    SemanticClass(5, "building", "建筑物主体", 1, (225, 100, 65)),
    SemanticClass(6, "roof", "屋顶", 1, (250, 170, 20)),
    SemanticClass(7, "solar_panel", "光伏板/光伏阵列", 1, (35, 90, 255)),
    SemanticClass(8, "tree_canopy", "树木/树冠", 2, (35, 165, 65)),
    SemanticClass(9, "shrub_grass", "灌木/草地/低矮植被", 2, (145, 220, 85)),
    SemanticClass(10, "vehicle", "车辆", 0, (245, 55, 195)),
    SemanticClass(11, "person_movable", "人员及其他可移动物体", 0, (250, 240, 50)),
    SemanticClass(12, "anomaly_low_support", "重建异常/低支持度区域", 0, (220, 40, 40)),
)

NUM_CLASSES = len(TAXONOMY_V1)
CLASS_BY_ID: dict[int, SemanticClass] = {c.id: c for c in TAXONOMY_V1}
CLASS_BY_KEY: dict[str, SemanticClass] = {c.key: c for c in TAXONOMY_V1}
FRAMETRAIL_CLASS_TO_LAYER: dict[str, int] = {
    str(c.id): c.default_frametrail_layer for c in TAXONOMY_V1
}


def palette_array() -> list[tuple[int, int, int]]:
    """Return RGB palette indexed by semantic class ID 0..NUM_CLASSES-1."""
    return [CLASS_BY_ID[i].rgb for i in range(NUM_CLASSES)]


def taxonomy_records() -> list[dict]:
    """Return serializable taxonomy list for semantic_manifest.json."""
    return [
        {
            "id": c.id,
            "key": c.key,
            "name": c.name_zh,
            "default_frametrail_layer": c.default_frametrail_layer,
        }
        for c in TAXONOMY_V1
    ]
