class_name ClothTuning
extends Resource
## Cloth feel, shared by every suit. Per-suit size, weight and cut live in assets/hero/suits/<id>.json.

@export var gravity := 9.8
@export var damping := 0.965            ## velocity kept per 1/60 s
@export var air := 2.4                  ## how strongly moving air carries the cloth
@export var air_limit := 0.045          ## softens drag at extreme speed
@export var flutter := 1.9
@export var flutter_speed := 3.2
@export var inertia := 0.22             ## how much of the body's acceleration the cloth feels
@export var inertia_max := 24.0         ## m/s2
@export var wake := 0.40                ## share of his speed the trailing air keeps
@export var wake_max := 15.0            ## m/s
@export var wake_rate := 2.6            ## 1/s
@export var unfold := 0.10
@export var max_fill := 0.86            ## how wide moving air holds the cape open
@export var iterations := 3
@export var min_width := 0.42           ## how tightly neighbouring folds may gather
@export var skin := 0.012               ## gap kept from the body
