# WINDHOVER — technical architecture

Godot **4.7.2-stable** (pinned), GDScript, **Mobile** renderer, landscape Android (arm64).
Target: steady 30 FPS on a mid-range phone, optional 60 FPS mode.

## Repository layout

```
project.godot  export_presets.cfg
assets/        generated, committed game assets (nothing is generated on the phone or in CI)
  hero/        glb, suit textures, hair
  city/        textures/, landmarks/, chunks/, plan data
  audio/       sfx, loops, voice/
  ui/  fonts/  fx/
data/          city.json (districts + 47 landmark records), suits.json, tuning/*.tres
scenes/        main.tscn and sub scenes
scripts/       core/ player/ camera/ powers/ world/ life/ ui/ audio/ fx/
shaders/
tools/         python asset builders (bpy, numpy), Godot tool scripts, capture + test runners
tests/         headless Godot tests
docs/          DESIGN.md TECH.md PROGRESS.md
```

Python tools run with `/opt/venv/bin/python` locally (`tools/requirements.txt` lists the pins).

## Conventions

* Typed GDScript, tabs, `class_name` for shared types. Files `snake_case.gd`.
* Metres, seconds, radians internally. +X east, −Z north, +Y up. **Street y = 0, sea y = −5.**
* Gameplay simulation runs in `_physics_process` at 60 Hz. Rendered transforms are interpolated, so
  feel is identical at 30 and 60 FPS.
* Physics layers: 1 world · 2 props (liftable) · 3 hero · 4 vehicles · 5 ice · 6 crowd.
* Every tunable lives in a resource under `data/tuning/` (flight, camera, touch, powers, world, cape).

## City geometry format

Everything architectural uses one vertex format and two opaque materials, so a whole chunk costs two
draw calls.

| attribute | meaning |
|---|---|
| `VERTEX` | metres, local to the chunk or landmark origin |
| `NORMAL` | outward |
| `UV` | **texture repeats** of the layer (1.0 = one full tile). `u` grows along `cross(up, normal)` (to the viewer's right when facing the wall), `v` grows downward. |
| `COLOR` | rgb = tint multiplier, a = baked sky visibility / AO |
| `CUSTOM0` (RGBA8) | r = layer index / 255, g = random seed per building, b = glow, a = flags |

Tangent is derived in the shader: `cross(up, normal)`, or +X for horizontal faces.

### Material set A — `facade` (1024 px layers)

Each layer is a seamless tile of **2 bays × 2 floors** (ground-floor layers: 2 bays × 1 floor).
Rooms behind the glass are drawn with interior mapping, one room per bay per floor.

Albedo array: RGB = base colour (no lighting baked, only soft cavity dirt), A = glass mask.
Detail array: R,G = tangent-space normal XY (OpenGL, +Y up), B = roughness, A = cavity AO.

| idx | name | bay × floor (m) |
|---|---|---|
| 0 | deco_limestone | 4.0 × 3.8 |
| 1 | deco_fluted | 3.6 × 3.8 |
| 2 | brick_red_sash | 3.6 × 3.4 |
| 3 | brick_buff_sash | 3.8 × 3.4 |
| 4 | brick_loft | 4.8 × 4.2 |
| 5 | brownstone | 3.2 × 3.6 |
| 6 | stucco_terrace | 3.8 × 3.3 |
| 7 | civic_arched | 4.8 × 6.0 |
| 8 | civic_rusticated | 4.8 × 4.8 |
| 9 | glass_blue | 3.0 × 3.9 |
| 10 | glass_bronze | 3.0 × 3.9 |
| 11 | ribbon_white | 6.0 × 3.8 |
| 12 | concrete_grid | 3.6 × 3.6 |
| 13 | metal_fins | 3.0 × 3.9 |
| 14 | warehouse_brick | 5.0 × 4.6 |
| 15 | corrugated_shed | 6.0 × 5.0 |
| 16 | white_tile | 4.2 × 3.8 |
| 17 | shop_classic (ground floor) | 4.5 × 4.8 |
| 18 | shop_cafe (ground floor) | 4.5 × 4.8 |
| 19 | lobby_deco (ground floor) | 4.5 × 5.4 |
| 20 | lobby_glass (ground floor) | 4.5 × 5.4 |
| 21 | loading_dock (ground floor) | 5.0 × 4.8 |
| 22 | stoop (ground floor, residential) | 3.6 × 3.8 |
| 23 | arcade_stone (ground floor, civic) | 4.8 × 5.4 |

### Material set B — `plain` (512 px layers, 4 m × 4 m tile unless noted)

| idx | name | idx | name |
|---|---|---|---|
| 0 | limestone_ashlar | 16 | asphalt |
| 1 | limestone_smooth | 17 | sidewalk (concrete flags) |
| 2 | brick_red | 18 | plaza_stone |
| 3 | brick_buff | 19 | cobble |
| 4 | brick_brown | 20 | grass |
| 5 | concrete | 21 | gravel_path |
| 6 | granite_dark | 22 | quay_stone |
| 7 | metal_panel | 23 | wood_planks |
| 8 | steel_riveted | 24 | corrugated |
| 9 | brass_brushed | 25 | red_track |
| 10 | verdigris_seam | 26 | dirt_field |
| 11 | roof_gravel | 27 | white_plaster |
| 12 | roof_membrane | 28 | rust_steel |
| 13 | slate_shingle | 29 | rock |
| 14 | clay_tile | 30 | sand |
| 15 | glass_plain | 31 | painted_white (road paint, slightly worn) |

Plain albedo: RGB = base colour, A = metallic. Detail array as above.

Delivered as atlases for Godot's Texture2DArray importer, layers in row-major order:
`facade_albedo.png`, `facade_detail.png` (4 columns × 6 rows of 1024), `plain_albedo.png`,
`plain_detail.png` (4 columns × 8 rows of 512). `layers.json` holds names and tile sizes in metres.

## LOD and streaming

* **far** — one merged mesh per chunk, always resident: the horizon never disappears.
* **mid** — full massing with ledges, crowns, rooftop plant. Resident set ordered by travel direction.
* **near** — props, street furniture, trees, signs, parked cars (MultiMesh per type per chunk).
* **collision** — one static body per city block, created ahead along the velocity vector and across
  likely turns.
* **sun map** — a world-space texture storing, for the fixed sun, the height below which each point is
  in shade. Every distant wall and street gets correct sun shadow for one texture sample. Realtime
  cascades take over near the hero.
* Beyond the coast the ocean is endless: far out at sea the world wraps, so straight-line flight at
  full speed never ends and always finds the coast again.

## Budgets (per frame, mid-range phone)

≤ 350 draw calls · ≤ 600 k triangles · one directional light, 2 cascades · hero ≤ 45 k triangles ·
script time ≤ 8 ms on device.
