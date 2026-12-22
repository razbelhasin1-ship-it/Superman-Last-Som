class_name TestCase
extends Node3D
## Base for headless tests. Override run(); use check() and ticks(). See tests/runner.gd.

var fails := 0
var checks := 0
var quiet_ok := false


func run() -> void:
	pass


func check(ok: bool, what: String) -> void:
	checks += 1
	if not ok:
		fails += 1
	if not ok or not quiet_ok:
		print(("  ok    " if ok else "  FAIL  ") + what)


func ticks(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


func frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame


func box(center: Vector3, size: Vector3, layer := 1) -> StaticBody3D:
	var b := StaticBody3D.new()
	var c := CollisionShape3D.new()
	var s := BoxShape3D.new()
	s.size = size
	c.shape = s
	b.add_child(c)
	b.position = center
	b.collision_layer = layer
	add_child(b)
	return b
