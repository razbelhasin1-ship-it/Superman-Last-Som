extends Node
## Saved preferences. Everything the player can change lives in `values`; writes are debounced.

signal changed(key: String)

const PATH := "user://settings.cfg"

const DEFAULTS := {
	"suit": "windhover",
	# controls
	"control_scale": 1.0,
	"look_sensitivity": 1.0,
	"aim_sensitivity": 0.75,
	"dead_zone": 0.12,
	"left_handed": false,
	"invert_pitch": false,
	"invert_look": false,
	"boost_latch": true,
	"auto_recenter": true,
	"haptics": true,
	# sound
	"vol_master": 0.9,
	"vol_flight": 0.9,
	"vol_powers": 0.9,
	"vol_city": 0.8,
	"vol_voice": 1.0,
	"vol_music": 0.6,
	"subtitles": true,
	# picture
	"quality": 1,               # 0 light, 1 balanced, 2 rich
	"fps": 30,
	"render_scale": 0.0,        # 0 = automatic
	"reduced_motion": false,
	"speed_effects": true,
	# map
	"map_labels": true,
	"landmark_markers": false,
}

var values := DEFAULTS.duplicate()
var _dirty := false
var _timer := 0.0


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	load_from_disk()
	apply_engine()


func load_from_disk() -> void:
	var cfg := ConfigFile.new()
	if cfg.load(PATH) != OK:
		return
	for k: String in DEFAULTS:
		var v: Variant = cfg.get_value("settings", k, DEFAULTS[k])
		if typeof(v) == typeof(DEFAULTS[k]) or (v is float and DEFAULTS[k] is int) or (v is int and DEFAULTS[k] is float):
			values[k] = v


func save_now() -> void:
	var cfg := ConfigFile.new()
	for k: String in values:
		cfg.set_value("settings", k, values[k])
	cfg.save(PATH)
	_dirty = false


func read(key: String) -> Variant:
	return values.get(key, DEFAULTS.get(key))


func number(key: String) -> float:
	return float(values.get(key, DEFAULTS.get(key, 0.0)))


func flag(key: String) -> bool:
	return bool(values.get(key, DEFAULTS.get(key, false)))


func write(key: String, value: Variant) -> void:
	if values.get(key) == value:
		return
	values[key] = value
	_dirty = true
	_timer = 0.4
	if key in ["fps", "quality"]:
		apply_engine()
	changed.emit(key)


func apply_engine() -> void:
	Engine.max_fps = int(values["fps"])
	DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_ENABLED)


func _process(delta: float) -> void:
	if _dirty:
		_timer -= delta
		if _timer <= 0.0:
			save_now()


func _notification(what: int) -> void:
	if what in [NOTIFICATION_APPLICATION_PAUSED, NOTIFICATION_WM_CLOSE_REQUEST, NOTIFICATION_WM_GO_BACK_REQUEST]:
		if _dirty:
			save_now()


func haptic(ms: int, strength := 0.5) -> void:
	if flag("haptics") and DisplayServer.is_touchscreen_available():
		Input.vibrate_handheld(ms, strength)
