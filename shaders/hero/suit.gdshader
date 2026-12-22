shader_type spatial;
render_mode cull_back;
// Fabric layer. Albedo alpha = glow mask. ORM: occlusion, roughness, metallic.
uniform sampler2D albedo_tex : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D normal_tex : hint_normal, filter_linear_mipmap;
uniform sampler2D orm_tex : hint_default_white, filter_linear_mipmap;
uniform sampler2D weave_tex : hint_normal, filter_linear_mipmap, repeat_enable;
uniform float weave_scale = 90.0;
uniform float weave_depth = 0.55;
uniform float normal_depth = 1.0;
uniform vec3 glow_col : source_color = vec3(1.0, 0.45, 0.12);
uniform float glow = 0.0;
uniform float sheen = 0.10;
uniform float frost : hint_range(0.0, 1.0) = 0.0;

void fragment() {
	vec4 a = texture(albedo_tex, UV);
	vec3 orm = texture(orm_tex, UV).rgb;
	vec3 n = texture(normal_tex, UV).xyz;
	vec3 w = texture(weave_tex, UV * weave_scale).xyz;
	n.xy += (w.xy - 0.5) * weave_depth * (1.0 - orm.b);
	NORMAL_MAP = n;
	NORMAL_MAP_DEPTH = normal_depth;
	ALBEDO = a.rgb * mix(0.45, 1.0, orm.r);
	float f = pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 3.0);
	ALBEDO += (a.rgb * 0.6 + 0.10) * f * sheen * (1.0 - orm.b);
	ROUGHNESS = orm.g;
	METALLIC = orm.b;
	SPECULAR = 0.35;
	AO = orm.r;
	EMISSION = glow_col * a.a * glow;
}
