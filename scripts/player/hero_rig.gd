class_name HeroRig
extends Node3D
## Puts the hero together on one shared skeleton: head, eyes, hands, hair, suit and cloth.
## Everything else (animation, powers, wardrobe) talks to bones and facial shapes by name.

const SUITS := "res://assets/hero/suits/"

var skel: Skeleton3D
var bone: Dictionary = {}            ## name -> index
var rest: PackedVector3Array = []    ## model-space joint positions of the A-pose
var suit_id := ""
var suit_info: Dictionary = {}
var head: MeshInstance3D
var eyes: MeshInstance3D
var hands: MeshInstance3D
var hair: MeshInstance3D
var suit: MeshInstance3D
var cloth: Array[Cloth] = []
var eye_mat: ShaderMaterial
var fabric_mat: ShaderMaterial
var trim_mat: ShaderMaterial

var _skin: Skin
var _shapes: Dictionary = {}
var _heat := 0.0


func _init() -> void:
	name = "HeroRig"


func build() -> void:
	skel = Skeleton3D.new()
	skel.name = "Skeleton"
	add_child(skel)
	var d: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://assets/hero/skeleton.json"))
	for b: Dictionary in d.bones:
		var i := skel.add_bone(b.name)
		bone[b.name] = i
		if int(b.parent) >= 0:
			skel.set_bone_parent(i, int(b.parent))
		var p := Vector3(b.pos[0], b.pos[1], b.pos[2])
		skel.set_bone_rest(i, Transform3D(Basis.IDENTITY, p))
		rest.append(p + (rest[int(b.parent)] if int(b.parent) >= 0 else Vector3.ZERO))
	skel.reset_bone_poses()
	_skin = skel.create_skin_from_rest_transforms()
	head = _part("Head", load("res://assets/hero/hero_head.res"))
	eyes = _part("Eyes", load("res://assets/hero/hero_eyes.res"))
	hands = _part("Hands", load("res://assets/hero/hero_hands.res"))
	hair = _part("Hair", null)
	suit = _part("Suit", null)
	eye_mat = (load("res://assets/hero/eye.tres") as ShaderMaterial).duplicate()
	for i in eyes.mesh.get_surface_count():
		eyes.set_surface_override_material(i, eye_mat)
	hands.set_surface_override_material(0, load("res://assets/hero/hands.tres"))
	for i: int in 4:
		head.set_surface_override_material(i, load("res://assets/hero/%s.tres" % ["skin", "lashes", "mouth", "fuzz"][i]))
	for i in head.get_blend_shape_count():
		_shapes[(head.mesh as ArrayMesh).get_blend_shape_name(i)] = i


func _part(n: String, m: Mesh) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.name = n
	mi.mesh = m
	mi.skin = _skin
	skel.add_child(mi)
	mi.skeleton = NodePath("..")
	mi.custom_aabb = AABB(Vector3(-1.4, -0.4, -1.4), Vector3(2.8, 2.8, 2.8))
	return mi


func wear(id: String) -> void:
	if id == suit_id:
		return
	suit_id = id
	suit_info = JSON.parse_string(FileAccess.get_file_as_string(SUITS + id + ".json"))
	suit.mesh = load(SUITS + id + ".res")
	fabric_mat = ShaderMaterial.new()
	fabric_mat.shader = load("res://shaders/hero/suit.gdshader")
	fabric_mat.set_shader_parameter("albedo_tex", load(SUITS + id + "_albedo.png"))
	fabric_mat.set_shader_parameter("normal_tex", load(SUITS + id + "_normal.png"))
	fabric_mat.set_shader_parameter("orm_tex", load(SUITS + id + "_orm.png"))
	fabric_mat.set_shader_parameter("weave_tex", load("res://assets/hero/weave_normal.png"))
	trim_mat = (load("res://assets/hero/trim.tres") as ShaderMaterial).duplicate()
	var ex: Dictionary = suit_info.extra
	for k: String in ex.get("fabric", {}):
		fabric_mat.set_shader_parameter(k, _param(ex.fabric[k]))
	for k: String in ex.get("trim", {}):
		trim_mat.set_shader_parameter(k, _param(ex.trim[k]))
	suit.set_surface_override_material(0, fabric_mat)
	suit.set_surface_override_material(1, trim_mat)
	var h: String = suit_info.hair
	hair.mesh = load("res://assets/hero/hair_%s.res" % h) if h != "" else null
	if hair.mesh:
		hair.set_surface_override_material(0, load("res://assets/hero/%s.tres" % ("curls" if h == "curls" else "hair")))
	hands.visible = not ex.get("gloves", false)
	for c in cloth:
		c.queue_free()
	cloth.clear()
	for i in (suit_info.cloth as Array).size():
		var c := Cloth.new()
		c.setup(self, suit_info.cloth[i], SUITS + id, i)
		add_child(c)
		cloth.append(c)


func _param(v: Variant) -> Variant:
	if v is Array and (v as Array).size() == 3:
		return Color(v[0], v[1], v[2])
	return v


## Facial shape weight by name.
func face(n: String, v: float) -> void:
	if _shapes.has(n):
		head.set_blend_shape_value(_shapes[n], clampf(v, 0.0, 1.2))


## Eye glow for heat, 0..1.
func set_heat(v: float) -> void:
	if absf(v - _heat) > 0.001:
		_heat = v
		eye_mat.set_shader_parameter("heat", v)


## World transform of a bone after this frame's pose.
func bone_xf(n: String) -> Transform3D:
	return skel.global_transform * skel.get_bone_global_pose(bone[n])


func pupil(side: String) -> Vector3:
	return bone_xf("eye_" + side) * Vector3(0, 0, -0.0158)
