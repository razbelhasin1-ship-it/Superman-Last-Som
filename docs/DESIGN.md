# WINDHOVER — design bible

A single-player, third-person, fully 3D free-roam flight game for landscape Android phones.
Everything here (hero, wardrobe, city, landmarks, emblem, bells, voice) is original to this project.

> Test of success: ten minutes in, markers off, nothing assigned to you — you still want to turn
> around and fly through Carillon one more time.

## Pillars

1. **Flight** — animation, cape, camera, sound, two-thumb control.
2. **Heat**, then the other powers and what they do to the world.
3. **Carillon** — holds up at walking speed and at supersonic speed.
4. Opening scene, twelve suits, a quiet interface.

Pure free roam. No missions, enemies, fights, rescues, races, collectibles, progression, fuel,
stamina or cooldowns. Citizens never assign tasks. Hovering and doing nothing is a valid way to play.

## The hero

**Windhover** — dockers' name for the figure who hangs motionless in the wind over the harbour, the
way a kestrel does ("windhover" is the old country name for the kestrel). By day he is **Corin Fenn**,
keeper of the 47 bells in the Carillon tower.

* Early thirties, warm brown skin, tight dark curls cropped at the sides, short full beard, hazel
  eyes, a small nick through the left eyebrow. Long-limbed and athletic rather than massive.
* Voice: unhurried, warm, quietly curious.
* Emblem: **the hanging bird** — two swept wing strokes over a narrow tail diamond, open at the
  centre. It is worn as wing-shaped geometry across the collarbones, never inside a badge.
* Palette comes from the bird: slate, cream, russet, saffron, dark bar.

| role | hex |
|---|---|
| slate (body) | `#2B3642` |
| cream (wing yoke) | `#E8DCC3` |
| russet (cape) | `#B8481C` |
| saffron (emblem, trims) | `#F0A32A` |
| dark bar (cape hem) | `#33201A` |

## The wardrobe — exactly twelve

All available from the first second, identical powers, one shared skeleton.

| # | id | name | silhouette read | cloth |
|---|---|---|---|---|
| 1 | windhover | Windhover | open hawk collar, cream wing yoke | swallow-tailed cape, dark bars at the hem |
| 2 | bellkeeper | Bellkeeper | work coat, rolled sleeves, leather gloves, bell buttons | two long coat tails from the waist |
| 3 | kittiwake | Kittiwake | feather-scalloped shoulder caps, close cap hood | twin narrow ribbons, black dipped tips |
| 4 | foundry | Foundry | gorget, big pauldrons, plated shins, glowing seams | half-length split leather cape |
| 5 | longwinter | Long Winter | fur mantle, long tied-back hair, heavy beard, wrapped forearms | full cloak, wide |
| 6 | matinee | Matinee | flying jacket, jodhpurs, tall lace boots, goggles pushed up | long white scarf |
| 7 | inkline | Inkline | cel-shaded, ink outlines, big wedge torso | short triangular cape |
| 8 | bigtop | Big Top | circus strongman: striped singlet, bare arms, champion belt, curled moustache | short shoulder cape |
| 9 | concourse | Concourse | high stand collar, sunburst chest, sash | half-cape from the left shoulder only |
| 10 | smallhours | Small Hours | deep hood, constellation lights | long cloak with star-map lining |
| 11 | stormglass | Stormglass | faceted glass plates, forearm/calf fins, lightning filaments | none |
| 12 | tidewright | Tidewright | copper diver's ring collar, ribbed suit, porthole, weighted boots | heavy scaled sea-curtain cape |

## The city of Carillon

"The city that wakes to bells." Sunlit pale stone, stepped deco crowns, brass and verdigris, elevated
railways, glass conservatories, working docks. Mid-morning light from the south-east.

Units are metres. **+X east, −Z north, +Y up. Street level y = 0. Sea level y = −5.**
The Carillon stands at the origin. Bell Avenue (z = 0) runs from its plaza east to the harbour basin.

```
            NORTH  z=-4220   green ridge and fields beyond
   west  +-----------------------------+--------+
   bank  | 4 RACEWELL   | 3 LINDENWAY           |
  (hills)#Quarry Br.    |                       |
         +--------------+-----------+-----------+---+
  Rowan  | 2 ASSEMBLY HILL          | 1 SALTMARKET   |
  River  |                          |            ====|= Lantern Bridge (N-S, x=2430)
         +-----------+--------------+-------+ basin  =      THE SOUND  -> open ocean
         | 7 QUAD-   | 6 BELLMEAD           |        =
         |  RANGLE   |  (Carillon 0,0) ->-->| Bell Avenue
         +-----------+                      +----====+
         | 5 ORCHARD |                      | 8 GULL     |
         |   ROW     |                      |   HARBOR   |          (11) SORREL ISLAND
         +-----------+-----------+-Ferrygate Br.--------+               4150,1700
  ~~~~~~~~~~~~~ the Tannery Cut (canal) ~~~~~~~~~~~~~~~~
         | 10 FURNACE   |  9 TANNERY SIDE     |
  Narrows#   POINT      |  (rotated grid)    /
   Bridge +-------------+------------------+   z=3900
```

West bank – city – Sound – Sorrel Island is 8.4 km (24 s at 350 m/s); north–south is 8.1 km (23 s).

### The 47 sites

UPTOWN
1. **Saltmarket** — waterfront warehouses and a neighbourhood bar: *Lantern Bridge*, *The Plumb Line*, *Saltmarket Basin*.
2. **Assembly Hill** — monumental civic steps: *Assembly House*, *Constabulary Hall*, *High Court of Carillon*, *Engine House No. 1*, *The Signal Office*.
3. **Lindenway** — lawns and a formal approach: *The Palm House*, *Overlook Green*, *Mint & Merchant Bank*, *Hall of Treaties*.
4. **Racewell** — stadium skyline: *Quarry Bridge*, *Racewell Oval*.

MIDTOWN
5. **Orchard Row** — apartment terraces: *17 Thimble Street* (the bell-keeper's flat), *St. Brannock Hospital*, *The Heliostat*.
6. **Bellmead** — broad boulevards and a green park: *Bellmead Park*, *The Lanes*, *Marquee Theatre*, *Larkin Laboratories*, *Museum of Made Things*, *The Carillon*, *Hotel Averline*, *The Stacks*.
7. **Quadrangle** — campus courtyards: *University of Carillon*, *School of Movement*, *Museum of Unlikely Machines*, *Finch Street School*.
8. **Gull Harbor** — piers and ferry slips: *Ferrygate Bridge*, *402 Pemberton Row* (Ines Marlow, ferry pilot), *Wavelength House*.

DOWNTOWN
9. **Tannery Side** — corporate towers against older street blocks: *Halloran Spire*, *Halloran Plaza*, *Quill & Crane*, *Penhallow Shipping*, *Brightwork*, *Tessellate*, *Goodspeed Elevator Co.*, *Marchetti Motors*.
10. **Furnace Point** — cranes, furnaces, freight yards, docks: *Narrows Bridge*, *Halloran Proving Ground*, *Calloway Dyeworks*, *Albatross Aerospace*, *The Automata Works*, *Number Nine Steelworks*.

ISLAND
11. **Sorrel Island** — *Sorrel Light & Fort*.

### Signature shapes

* **The Carillon** — 312 m stepped limestone tower. Open belfry you can fly through, 14 m Great Bell
  ("Old Merrin") on the axis, 46 smaller bells on two brass rails, five-metre gilt letters CARILLON
  standing free on the parapet of all four faces, verdigris crown, a turning gilt weathervane. Fast
  passes make the bells hum.
* **Lantern Bridge** — suspension bridge, glass lantern caps on both towers, road and rail.
* **Quarry Bridge** — seven-arch stone viaduct. **Ferrygate Bridge** — twin-tower vertical lift.
  **Narrows Bridge** — cable-stayed from one A-frame pylon pair.
* **Palm House** — 60 m glass barrel vault with flyable nave and reflecting pool.
* **Halloran Spire** — 380 m dark hexagonal prism with a needle's eye cut clean through it.
* **Heliostat** — slim solar tower in a ring of tilting mirrors. **Racewell Oval** — mast-hung cable roof.
* **Penhallow Shipping** — a ship's prow. **Marchetti Motors** — a banked test track on the roof.
* **Sorrel Light & Fort** — walls that follow the island's contour, a lighthouse on the seaward point.

## Opening scene — "First Bell" (13.1 s, real time, selected suit, gameplay rig)

Original staging on the brief's beats. Dawn haze over the skyline; he hangs in the wind at belfry height.

| t | beat |
|---|---|
| 0.0–3.0 | Low three-quarter view from his right, city and harbour in haze behind and below. Cape streams. Eyes closed. |
| 3.0–6.0 | Camera glides in on a slow arc towards his front, rising to chest height. A gull crosses. |
| 6.0–8.2 | A single bell tolls far below. Chest rises. Eyes open around 7.4 s and find the horizon. |
| 8.2–9.8 | Settle into a head-and-shoulders portrait, sun rimming hair and cheek. |
| 9.8–11.4 | "Let's see what today brings." Lips synced to the take. |
| 11.4–13.1 | Small smile, soft blink, fade over the last 0.8 s. |

The fade lifts on Windhover already cruising east past the gilt letters, level with the Great Bell,
Bell Avenue open ahead. Skip lands in exactly the same state.

## Powers

Heat · Gale (strong breath) · Frost (cold breath, ice shelves) · Lift/Place/Drop/Throw · Far sight ·
X-ray · Listen (directional hearing) · ground super-speed · leap into flight. Nothing can hurt him.
Heat reads ember-red with a white-gold core.
