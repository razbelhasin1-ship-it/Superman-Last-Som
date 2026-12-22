extends Node
## Global state and the few shared references systems need to find each other.

enum State { BOOT, MENU, OPENING, PLAY, PAUSED }

signal state_changed(from: State, to: State)
signal suit_changed(id: String)
signal toast(text: String)

const SEA := -5.0

var state: State = State.BOOT
var hero: Node3D            ## HeroController
var camera_rig: Node3D      ## ChaseCamera
var city: Node3D            ## City streamer
var time := 0.0             ## world clock: drives signals, trains, ferries, bells. Pauses with play.
var dev := false            ## developer checks enabled (never in the player's build)


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	dev = OS.is_debug_build() and "--dev" in OS.get_cmdline_user_args()


func _process(delta: float) -> void:
	if state != State.PAUSED:
		time += delta


func set_state(s: State) -> void:
	if s == state:
		return
	var old := state
	state = s
	get_tree().paused = s == State.PAUSED
	state_changed.emit(old, s)


func playing() -> bool:
	return state == State.PLAY


func say(text: String) -> void:
	toast.emit(text)
