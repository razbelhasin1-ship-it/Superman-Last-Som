extends SceneTree
## Converts WHM1 files into native mesh resources.
## godot --headless --path . --script tools/godot/build_mesh.gd -- in1.whm out1.res in2.whm out2.res ...


func _init() -> void:
	var a := OS.get_cmdline_user_args()
	for i in range(0, a.size() - 1, 2):
		convert_file(a[i], a[i + 1])
	quit()


func convert_file(src: String, dst: String) -> void:
	var raw := FileAccess.get_file_as_bytes(src)
	assert(raw.slice(0, 4).get_string_from_ascii() == "WHM1")
	var n := raw.decode_u32(4)
	var head: Dictionary = JSON.parse_string(raw.slice(8, 8 + n).get_string_from_utf8())
	var base := 8 + n
	var im := ImporterMesh.new()
	for b: String in head.blend_names:
		im.add_blend_shape(b)
	im.set_blend_shape_mode(Mesh.BLEND_SHAPE_MODE_NORMALIZED)
	var flags := 0
	for s: Dictionary in head.surfaces:
		var arr := []
		arr.resize(Mesh.ARRAY_MAX)
		flags = 0
		for k: String in s.arrays:
			var o: Array = s.arrays[k]
			var b := raw.slice(base + int(o[0]), base + int(o[0]) + int(o[1]))
			match k:
				"vertex": arr[Mesh.ARRAY_VERTEX] = b.to_vector3_array()
				"normal": arr[Mesh.ARRAY_NORMAL] = b.to_vector3_array()
				"tangent": arr[Mesh.ARRAY_TANGENT] = b.to_float32_array()
				"uv": arr[Mesh.ARRAY_TEX_UV] = b.to_vector2_array()
				"uv2": arr[Mesh.ARRAY_TEX_UV2] = b.to_vector2_array()
				"color": arr[Mesh.ARRAY_COLOR] = b.to_color_array()
				"bones": arr[Mesh.ARRAY_BONES] = b.to_int32_array()
				"weights": arr[Mesh.ARRAY_WEIGHTS] = b.to_float32_array()
				"index": arr[Mesh.ARRAY_INDEX] = b.to_int32_array()
				"custom0":
					arr[Mesh.ARRAY_CUSTOM0] = b
					flags |= Mesh.ARRAY_CUSTOM_RGBA8_UNORM << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT
		if head.compress and not s.arrays.has("bones") and s.blend.is_empty():   # Godot skins and morphs uncompressed vertices only
			flags |= Mesh.ARRAY_FLAG_COMPRESS_ATTRIBUTES
		var blends := []
		for bl: Array in s.blend:
			var ba := []
			ba.resize(Mesh.ARRAY_MAX)
			ba[Mesh.ARRAY_VERTEX] = raw.slice(base + int(bl[0][0]), base + int(bl[0][0]) + int(bl[0][1])).to_vector3_array()
			ba[Mesh.ARRAY_NORMAL] = raw.slice(base + int(bl[1][0]), base + int(bl[1][0]) + int(bl[1][1])).to_vector3_array()
			if arr[Mesh.ARRAY_TANGENT] != null:
				ba[Mesh.ARRAY_TANGENT] = arr[Mesh.ARRAY_TANGENT]
			blends.append(ba)
		im.add_surface(Mesh.PRIMITIVE_TRIANGLES, arr, blends, {}, null, s.name, flags)
		if s.material != "" and ResourceLoader.exists(s.material):
			im.set_surface_material(im.get_surface_count() - 1, load(s.material))
	if head.lods:
		im.generate_lods(25.0, 60.0, [])
	var m := im.get_mesh()
	for k: String in head.meta:
		m.set_meta(k, head.meta[k])
	DirAccess.make_dir_recursive_absolute(dst.get_base_dir())
	var e := ResourceSaver.save(m, dst, ResourceSaver.FLAG_COMPRESS)
	var tris := 0
	for i in m.get_surface_count():
		tris += m.surface_get_array_index_len(i) / 3
	print("%s: %d surfaces, %d tris, %s%s" % [dst, m.get_surface_count(), tris, m.get_aabb().size, "" if e == OK else "  SAVE FAILED %d" % e])
