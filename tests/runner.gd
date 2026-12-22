extends Node
## godot --headless --fixed-fps 60 --path . res://tests/runner.tscn -- <test name>
## Exits 0 on success, 1 on failed checks, 3 when a script error stopped the test early.

const LIMIT := 60.0 * 240.0     ## simulated frames before a silent test counts as dead

var _done := false
var _frames := 0.0


func _ready() -> void:
	var args := OS.get_cmdline_user_args()
	var test_name := args[0] if args.size() > 0 else ""
	print(test_name)
	var script: GDScript = load("res://tests/%s.gd" % test_name)
	if script == null or not script.can_instantiate():
		print("  FAIL  cannot load ", test_name)
		get_tree().quit(3)
		return
	var t: TestCase = script.new()
	add_child(t)
	await t.run()
	_done = true
	print("  %s: %d checks, %d failed" % [test_name, t.checks, t.fails])
	get_tree().quit(1 if t.fails > 0 else 0)


func _process(_d: float) -> void:
	_frames += 1.0
	if not _done and _frames > LIMIT:
		print("  FAIL  test never finished (script error above?)")
		get_tree().quit(3)
